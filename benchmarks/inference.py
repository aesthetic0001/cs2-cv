"""Benchmark the released detector on CUDA and optionally time a replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import torch

from cs2_detector.model import Detector
from cs2_detector.predict import predict


@torch.inference_mode()
def forward_speed(state, batch):
    width, height = state["image_size"]
    net = Detector(head_type=state["head_type"], stride4=state["stride4"],
                   extra_csp=state["extra_csp"], p2_post_depth=state["p2_post_depth"])
    net.load_state_dict(state["model"], strict=True)
    net.eval().to(device="cuda", dtype=torch.float16, memory_format=torch.channels_last)
    x = torch.randn(batch, 3, (height + 31) // 32 * 32, width, device="cuda",
                    dtype=torch.float16).to(memory_format=torch.channels_last)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(20):
            net(x)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        outputs = net(x)
    assert all(v.isfinite().all() for v in outputs)
    count = 128 if batch == 1 else 16
    samples = []
    for _ in range(7):
        start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
        start.record()
        for _ in range(count):
            graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / count)
    ms = median(samples[1:])
    return {"ms_per_batch": ms, "fps": batch * 1000 / ms, "samples_ms": samples[1:]}


class CountingSink:
    def __init__(self, file):
        self.file = file
        self.frames = 0
        self.detections = 0

    def write(self, row):
        self.file.write(row)
        self.frames += 1
        self.detections += row.count('"side":')


def replay_speed(path, checkpoint, batch):
    trials = []
    for _ in range(4):
        with open(os.devnull, "w") as file:
            sink = CountingSink(file)
            torch.cuda.synchronize()
            start = perf_counter()
            predict(path, checkpoint, sink, torch.device("cuda"), batch, 1, 0.37)
            torch.cuda.synchronize()
            elapsed = perf_counter() - start
            trials.append((sink.frames, sink.detections, elapsed))
    assert trials[0][0] > 0 and all(t[:2] == trials[0][:2] for t in trials)
    return {"frames": trials[0][0], "detections": trials[0][1],
            "fps": median(n / elapsed for n, _, elapsed in trials[1:]),
            "samples_seconds": [t[2] for t in trials[1:]]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--video", type=Path)
    p.add_argument("--synthetic-video", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    report = {"gpu": torch.cuda.get_device_name(), "torch": str(torch.__version__),
              "cuda": torch.version.cuda, "checkpoint_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "input_wh": state["image_size"], "forward_fp16_cudagraph": {}}
    for batch in (1, 16, 24):
        torch.cuda.empty_cache()
        report["forward_fp16_cudagraph"][batch] = forward_speed(state, batch)
    if args.video:
        torch.cuda.empty_cache()
        report["video_kind"] = "synthetic FFmpeg testsrc2" if args.synthetic_video else "provided clip"
        report["replay_precision"] = "BF16 autocast" if torch.cuda.is_bf16_supported() else "FP32"
        report["replay_threshold"] = 0.37
        report["replay"] = {b: replay_speed(args.video, args.checkpoint, b) for b in (1, 16)}
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
