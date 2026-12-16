# CS2 Player Detector

A PyTorch detector for visible players in Counter-Strike 2 replay videos. It exports an approximate full-body bounding box, an absolute CT or T label, and a confidence score per detection.

[Hugging Face checkpoint](https://huggingface.co/aesthetic0001/cs2-player-detector) · [Architecture](docs/architecture.md) · [Experiments and findings](docs/experiments.md)

![Architecture of the released CS2 Player Detector](docs/detector-architecture.png)

## Run on a replay video

From the repository root, use an environment with Python and compatible PyTorch and torchvision builds. For GPU inference, install a CUDA build suitable for your driver.

```bash
python -m pip install -r requirements.txt
hf download aesthetic0001/cs2-player-detector cs2-player-detector.pt --local-dir checkpoints
python -m cs2_detector.predict path/to/replay.mp4 \
  --checkpoint checkpoints/cs2-player-detector.pt \
  --output detections.jsonl --device cuda --batch 16 --score-threshold 0.37
```

Use `--device cpu` for CPU inference. Set `--frame-stride 2` to process every second frame. The output path must be new. Each JSONL row contains `frame_idx`, `seconds`, and a list of detections containing `side`, `score`, and `bbox`. Boxes use `[x_min, y_min, x_max, y_max]` in source-video pixels. Scores are sigmoid outputs. The 0.37 cutoff was selected by validation F1.

The weights use this repository's custom PyTorch loader. For local use, either `checkpoints/cs2-player-detector.pt` or the retained `checkpoints/best.pt` works with the predictor. The latter also contains optimizer and scaler state.

## Accuracy

| Split | Sampled frames | mAP50 | mAP75 | mAP50–95 |
|---|---:|---:|---:|---:|
| Validation | 26,246 | 82.96% | 67.23% | 56.55% |
| Held-out test | 21,185 | 85.40% | 70.68% | 58.54% |

Both splits contain two matches and were evaluated at a frame stride of 16. The test checkpoint scored **84.78% AP50 for CT** and **86.01% AP50 for T**. At the validation-selected score cutoff of 0.37, test player detection reached **93.21% precision**, **80.02% recall**, and **86.12% F1** at IoU 0.50, ignoring team for matching. Team accuracy among matched detections was **99.62%**. [Validation metrics](docs/experiments/lr-continuation-validation.json) · [Test metrics](docs/experiments/lr-continuation-test.json)

## Inference performance

Measured on an RTX 3080 with the published checkpoint, PyTorch 2.11, and CUDA 12.8. The model takes 960 × 540 inputs padded to 960 × 544.

| Measurement | Batch size | Throughput | Time per batch |
|---|---:|---:|---:|
| FP16 model forward, CUDA Graph | 1 | 260 FPS | 3.85 ms |
| FP16 model forward, CUDA Graph | 16 | 326 FPS | 49.08 ms |
| FP16 model forward, CUDA Graph | 24 | 319 FPS | 75.23 ms |
| BF16 video pipeline | 1 | 138 FPS | |
| BF16 video pipeline | 16 | 184 FPS | |

Forward timings use inputs already on the GPU. Video pipeline timings include checkpoint loading, video decoding, preprocessing, inference, NMS, and JSONL serialization to a null sink. The video workload used 960 synthetic 1280 × 720 HEVC frames at 32 FPS and yielded zero detections at a score cutoff of 0.37. Replay throughput can vary with codec and detection count. [Raw timings](docs/experiments/release-inference.json) · [Benchmark script](benchmarks/inference.py)

The checkpoint uses CSPNeXt-Tiny, four detection strides, all-to-all additive fusion, extra CSP refinement at P2 and P3, and one post-fusion CSP block at P2. Training and replay data were drawn from the [CounterStrike Dataset](https://huggingface.co/datasets/ArnieRamesh/CounterStrike-Dataset), released for noncommercial research under CC BY-NC 4.0 to the extent of the authors’ rights. Valve retains rights to the game assets. This model is released for noncommercial replay analysis and research.
