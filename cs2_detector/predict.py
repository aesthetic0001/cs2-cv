"""Write absolute CT/T detections for a replay clip as JSON Lines."""

import argparse
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

from .data import DEFAULT_SIZE, load_retained_index, open_video
from .model import STRIDES, Detector, detections, make_grid
from .train import prepare_images


@torch.inference_mode()
def predict(video_path, checkpoint, output, device, batch_size, frame_stride, threshold, int4_library=None):
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    width, height = saved.get("image_size", DEFAULT_SIZE)
    padded_height = (height + 31) // 32 * 32
    dtype = None
    if saved.get("format") == "cs2-detector-w4a4-v1":
        from .int4_detector import PackedDetector

        if device.type != "cuda" or int4_library is None:
            raise ValueError("Packed INT4 checkpoints require CUDA and --int4-library")
        model = PackedDetector.from_packed_state(saved, int4_library, device)
        strides = STRIDES
    else:
        model = Detector(head_type=saved.get("head_type", "linear"), stride4=saved.get("stride4", False),
                         learned_downsampling=saved.get("learned_downsampling", False),
                         prepool=saved.get("prepool", False), extra_csp=saved.get("extra_csp", False),
                         detail_branch=saved.get("detail_branch", "none"),
                         shared_classifier=saved.get("shared_classifier", False), p1_depth=saved.get("p1_depth", 1),
                         p1_post_depth=saved.get("p1_post_depth", 0),
                         p2_post_depth=saved.get("p2_post_depth", int(saved.get("p2_post_csp", False))))
        model.to(device=device, memory_format=torch.channels_last).eval()
        model.load_state_dict(saved["model"])
        strides = model.strides
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            dtype = torch.bfloat16
    mean = torch.tensor([123.675, 116.28, 103.53], device=device)[None, :, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device=device)[None, :, None, None]
    grid = make_grid(padded_height, width, device, strides)
    video = open_video(video_path)
    try:
        retained_index = load_retained_index(video_path.parent)
        retained = retained_index.get(video_path.name.removesuffix(".rgb.mp4")) if retained_index else None
        if retained is not None and round(video.get(cv2.CAP_PROP_FRAME_COUNT)) != len(retained):
            raise ValueError(f"Retained frame count does not match {video_path}")
        scale = np.array([
            video.get(cv2.CAP_PROP_FRAME_WIDTH) / width,
            video.get(cv2.CAP_PROP_FRAME_HEIGHT) / height,
        ] * 2)
        fps = video.get(cv2.CAP_PROP_FPS)
        frame = -1
        while True:
            images = np.full((batch_size, padded_height, width, 3), 114, dtype=np.uint8)
            indices = []
            while len(indices) < batch_size and video.grab():
                frame += 1
                if frame % frame_stride:
                    continue
                ok, image = video.retrieve()
                if not ok:
                    raise RuntimeError(f"Could not decode {video_path} frame {frame}")
                resized = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
                cv2.cvtColor(resized, cv2.COLOR_BGR2RGB, dst=images[len(indices), :height])
                indices.append(frame)
            if not indices:
                break
            with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
                logits, offsets = model(prepare_images(torch.from_numpy(images[:len(indices)]), device, mean, std))
            for index, frame_logits, frame_offsets in zip(indices, logits, offsets):
                boxes, scores, labels = detections(
                    frame_logits, frame_offsets, grid, width, height, threshold
                )
                boxes = boxes.cpu().numpy() * scale
                objects = [
                    {"side": ("CT", "T")[label], "score": score, "bbox": box.tolist()}
                    for box, score, label in zip(boxes, scores.tolist(), labels.tolist())
                ]
                source_index = index if retained is None else int(retained[index])
                row = {"frame_idx": source_index, "seconds": source_index / fps, "detections": objects}
                if retained is not None:
                    row["video_frame_idx"] = index
                output.write(json.dumps(row) + "\n")
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--int4-library", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--score-threshold", type=float, default=0.25)
    args = parser.parse_args()
    if args.batch < 1 or args.frame_stride < 1 or not 0 < args.score_threshold <= 1:
        parser.error("batch and stride must be positive and score threshold must be in (0, 1]")
    if args.output.exists():
        parser.error("output already exists")
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as output:
        temporary_path = Path(output.name)
        try:
            predict(
                args.video, args.checkpoint, output, torch.device(args.device),
                args.batch, args.frame_stride, args.score_threshold, args.int4_library,
            )
            output.close()
            os.link(temporary_path, args.output)
        finally:
            temporary_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
