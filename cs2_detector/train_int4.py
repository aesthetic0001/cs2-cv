"""Fine-tune detector weights and activations for packed INT4 inference."""

import argparse
from itertools import islice
import json
from pathlib import Path
import random

import torch

from . import data, model, train
from .benchmark_int4 import batches
from .int4_detector import PackedDetector, calibrate_scales, trace_detector
from .int4_qat import QatGraph
from .loss import loss


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/counterstrike-1k"))
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1 or args.lr <= 0:
        parser.error("Steps, batch size, and learning rate must be positive")

    torch.manual_seed(42)
    torch.set_num_threads(4)
    device = torch.device("cuda")
    detector = model.Detector().to(device=device, memory_format=torch.channels_last).eval()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    detector.load_state_dict(checkpoint["model"])
    scales = checkpoint.get("int4_scales")
    del checkpoint
    graph = trace_detector(detector)
    clips = data.load_clips(args.data, "train")
    mean = torch.tensor([123.675, 116.28, 103.53], device=device)[None, :, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device=device)[None, :, None, None]
    if scales is None:
        calibration = islice(batches(random.Random(52).sample(clips, 96), 127, 4), 24)
        with torch.no_grad():
            scales = calibrate_scales(
                graph, (train.prepare_images(images, device, mean, std) for images, *_ in calibration)
            )
    net = QatGraph(graph, scales, PackedDetector(graph, scales, args.library))
    optimizer = torch.optim.AdamW([
        {"params": detector.backbone.parameters(), "lr": args.lr / 4},
        {"params": [p for n, p in detector.named_parameters() if not n.startswith("backbone.")]},
    ], lr=args.lr, fused=True)
    scaler = torch.amp.GradScaler("cuda")
    grid = model.make_grid(data.PADDED_HEIGHT, data.WIDTH, device)
    dataset = data.ReplayFrames(clips, frame_stride=8, training=True, seed=42, saturation_jitter=True)
    loader = train.build_loader(dataset, args.batch_size, 4, True, training=True)
    totals = torch.zeros(2, device=device)
    step = 0
    for step, (images, targets, _, _) in enumerate(islice(loader, args.steps), 1):
        images = train.prepare_images(images, device, mean, std)
        targets = targets.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            logits, offsets = net.run(images)
        losses = loss(logits, offsets, targets, grid)
        total = losses[0] + 2 * losses[1]
        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()
        totals += torch.stack([value.detach() for value in losses])
        if step % 32 == 0 or step == args.steps:
            print(json.dumps({"steps": step, "frames": step * args.batch_size, "mean_loss": (
                (totals[0] + 2 * totals[1]) / step
            ).item()}), flush=True)
    if step != args.steps or not torch.isfinite(totals).all():
        raise RuntimeError("QAT did not complete with finite losses")
    torch.save({
        "model": detector.state_dict(),
        "int4_scales": scales,
        "qat_steps": step,
        "qat_frames": step * args.batch_size,
        "qat_lr": args.lr,
    }, args.output)


if __name__ == "__main__":
    main()
