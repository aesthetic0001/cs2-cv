"""Calibrate and evaluate the experimental packed INT4 detector on local replays."""

import argparse
from copy import deepcopy
from itertools import islice
import json
from pathlib import Path
import random
import statistics

import torch
from torch import nn

from . import data, model, train
from .int4_detector import PackedDetector, trace_detector


def batches(clips, stride, batch_size):
    dataset = data.ReplayFrames(clips, frame_stride=stride, seed=42)
    return train.build_loader(dataset, batch_size, 4, True, training=False)


def summarize(frames):
    metrics = {}
    for side, category in (("CT", 0), ("T", 1)):
        values = [train.average_precision(frames, category, iou / 100) for iou in range(50, 100, 5)]
        if any(value is None for value in values):
            raise ValueError(f"No {side} ground truth in the validation sample")
        metrics[f"{side}_AP50"] = values[0]
        metrics[f"{side}_AP50_95"] = statistics.mean(values)
    for metric in ("AP50", "AP50_95"):
        metrics[f"m{metric}"] = statistics.mean(metrics[f"{side}_{metric}"] for side in ("CT", "T"))
    return {**metrics, **train.localization_metrics(frames)}


def fp16_baseline(detector, reference=None):
    baseline = deepcopy(detector)
    if reference is not None:
        checkpoint = torch.load(reference, map_location="cpu", weights_only=True)
        baseline.load_state_dict(checkpoint["model"])
    for block in baseline.modules():
        if isinstance(block, model.ConvNormAct):
            block.conv = nn.utils.fusion.fuse_conv_bn_eval(block.conv, block.bn)
            block.bn = nn.Identity()
    baseline.half()

    def forward(images):
        return tuple(output.float() for output in baseline(images.half()))

    return forward


def fps(network, images, repeats=5, iterations=25):
    # Capture the same forward boundary and warm up both paths before timing.
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(4):
            network(images)
    torch.cuda.current_stream().wait_stream(stream)
    captured = torch.cuda.CUDAGraph()
    with torch.cuda.graph(captured, stream=stream):
        outputs = network(images)
    captured.replay()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            captured.replay()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / iterations)
    del outputs
    latency = statistics.median(times)
    return {"frames_per_second": images.shape[0] * 1000 / latency, "batch_ms": latency}


@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    device = torch.device("cuda")
    detector = model.Detector().to(device=device, memory_format=torch.channels_last).eval()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    detector.load_state_dict(state["model"])
    scales = state.get("int4_scales")
    del state
    mean = torch.tensor([123.675, 116.28, 103.53], device=device)[None, :, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device=device)[None, :, None, None]

    def prepare(images):
        return train.prepare_images(images, device, mean, std)

    if scales is None:
        train_clips = random.Random(52).sample(data.load_clips(args.data, "train"), 96)
        calibration = islice(batches(train_clips, 127, 4), 24)
        packed = PackedDetector.calibrate(
            detector, (prepare(images) for images, *_ in calibration), args.library
        )
    else:
        packed = PackedDetector(trace_detector(detector), scales, args.library)
    if args.packed_output:
        torch.save(packed.packed_state(), args.packed_output)
        artifact = torch.load(args.packed_output, map_location="cpu", weights_only=True)
        packed = PackedDetector.from_packed_state(artifact, args.library, device)
    mode = "native_int4_ptq" if scales is None else "native_int4_qat"
    networks = {"fp16": fp16_baseline(detector, args.float_reference), mode: packed}

    val_clips = data.load_clips(args.data, "val")
    if args.validation_clips:
        val_clips = random.Random(17).sample(val_clips, args.validation_clips)
    validation = batches(val_clips, args.validation_stride, args.batch_size)
    grid = model.make_grid(data.PADDED_HEIGHT, data.WIDTH, device)
    rows = {name: [] for name in networks}
    timings = {}
    seen = set()
    for images, targets, _, keys in validation:
        x = prepare(images)
        seen.update(keys)
        if not timings:
            for size in sorted({1, len(x)}):
                timings[size] = {name: fps(network, x[:size]) for name, network in networks.items()}
            print(json.dumps({"cuda_graph_forward": timings}), flush=True)
        for name, network in networks.items():
            logits, offsets = network(x)
            for frame_logits, frame_offsets, target in zip(logits, offsets, targets, strict=True):
                result = model.detections(
                    frame_logits, frame_offsets, grid, data.WIDTH, data.HEIGHT, 0.005, 50
                )
                rows[name].append((target.numpy(), *(value.cpu().numpy() for value in result)))
        if len(rows["fp16"]) % 1000 == 0:
            print(f'Evaluated {len(rows["fp16"])} frames', flush=True)

    return {
        "device": torch.cuda.get_device_name(device),
        "checkpoint": str(args.checkpoint),
        "float_reference": str(args.float_reference or args.checkpoint),
        "validation_frames": len(rows["fp16"]),
        "validation_clips": len(seen),
        "validation_stride": args.validation_stride,
        "cuda_graph_forward": timings,
        "accuracy": {name: summarize(frames) for name, frames in rows.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--float-reference", type=Path, help="Use a separate checkpoint for the FP16 control")
    parser.add_argument("--data", type=Path, default=Path("data/counterstrike-1k"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--packed-output", type=Path)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--validation-clips", type=int, default=32, help="Use zero for all validation clips")
    parser.add_argument("--validation-stride", type=int, default=64)
    args = parser.parse_args()
    report = json.dumps(run(args), indent=2) + "\n"
    if args.output:
        args.output.write_text(report)
    print(report, end="")


if __name__ == "__main__":
    main()
