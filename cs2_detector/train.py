"""Train and benchmark the detector on synchronized local CS2 clips."""

import argparse
import json
import os
import random
import signal
import time
from contextlib import contextmanager, nullcontext
from itertools import count
from pathlib import Path

import numpy as np
import torch
from torch.utils.checkpoint import checkpoint as recompute
from torch.utils.data import DataLoader

from .data import DEFAULT_SIZE, IGNORE, NATIVE_SIZE, ReplayFrames, load_clips
from .global_shuffle import GlobalBatchLoader
from .loss import ASSIGNMENTS, loss
from .model import CHECKPOINT_URL, HEAD_TYPES, Detector, detections, make_grid


@contextmanager
def _temporary_batchnorm_stats(module):
    # Recomputing activations during backward must not update running statistics twice.
    saved = []
    try:
        for layer in module.modules():
            if isinstance(layer, torch.nn.BatchNorm2d) and layer.track_running_stats:
                for name in ("running_mean", "running_var", "num_batches_tracked"):
                    buffer = getattr(layer, name)
                    saved.append((layer, name, buffer))
                    setattr(layer, name, buffer.clone())
        yield
    finally:
        for layer, name, buffer in saved:
            setattr(layer, name, buffer)


def _checkpoint_layer(module):
    forward = module.forward

    def run(x):
        if not torch.is_grad_enabled():
            return forward(x)
        return recompute(forward, x, use_reentrant=False,
                         context_fn=lambda: (nullcontext(), _temporary_batchnorm_stats(module)))

    module.forward = run


def enable_activation_checkpointing(model):
    """Reduce training memory while preserving parameter names and checkpoint layout."""
    if model.p2_post_fusion is not None:
        _checkpoint_layer(model.p2_post_fusion)
    if model.p1_depth > 1 or model.p1_post_depth:
        # Recomputing the entire P1 branch in one pass retains all high-resolution
        # block activations simultaneously. Recompute each block independently.
        detail = model.detail
        for csp in (detail.project[1], detail.post_fusion):
            if csp is not None:
                for layer in (csp.main_conv, *csp.blocks, csp.short_conv, csp.attention, csp.final_conv):
                    _checkpoint_layer(layer)
        for layer in (detail.project[0], *detail.mixers, detail.classifier, detail.regressor):
            _checkpoint_layer(layer)
    elif model.detail is not None:
        _checkpoint_layer(model.detail)
    for stage in model.backbone.children():
        _checkpoint_layer(stage)
    for group in (model.refinement.values(), model.classification, model.regression,
                  model.lateral, model.fusion.values()):
        for layer in group:
            _checkpoint_layer(layer)


def prepare_images(images, device, mean, std):
    images = images.to(device, non_blocking=True).permute(0, 3, 1, 2).float()
    return (images - mean) / std


def composite_augment(images, targets, rng, image_size=DEFAULT_SIZE):
    width, height = image_size
    choice = rng.random()
    if choice < 0.35:
        # shortcut: equal-size tiles avoid cropping labels in the pilot, vary the seams if this helps.
        tiles = torch.nn.functional.avg_pool2d(images[:, :, :height], 2)
        top = torch.cat((tiles, tiles.roll(1, dims=0)), dim=3)
        bottom = torch.cat((tiles.roll(2, dims=0), tiles.roll(3, dims=0)), dim=3)
        images = torch.cat((top, bottom, images[:, :, height:]), dim=2)
        boxes = targets.clone()
        boxes[..., :4] *= 0.5
        right = boxes.new_tensor([width // 2, 0, width // 2, 0, 0])
        down = boxes.new_tensor([0, height // 2, 0, height // 2, 0])
        targets = torch.cat((boxes, boxes.roll(1, 0) + right, boxes.roll(2, 0) + down,
                             boxes.roll(3, 0) + right + down), dim=1)
        return images, targets, "mosaic"
    if choice < 0.5:
        shift = len(images) // 2
        images = images.lerp(images.roll(shift, dims=0), rng.betavariate(8, 8))
        targets = torch.cat((targets, targets.roll(shift, dims=0)), dim=1)
        return images, targets, "mixup"
    return images, targets, None


def build_loader(dataset, batch_size, workers, cuda, training):
    settings = {"num_workers": workers, "pin_memory": cuda, "drop_last": training}
    if workers:
        settings.update(prefetch_factor=2, persistent_workers=True, multiprocessing_context="fork")
    return DataLoader(dataset, batch_size=batch_size, **settings)


def overlap(box, boxes):
    inter = np.maximum(0, np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]))
    area = np.prod(inter, axis=-1)
    union = np.prod(box[2:] - box[:2]) + np.prod(boxes[:, 2:] - boxes[:, :2], axis=-1) - area
    return area / np.maximum(union, 1e-7)


def average_precision(frames, category, threshold):
    ground_truth = [targets[targets[:, 4] == category, :4] for targets, *_ in frames]
    ignore = [targets[targets[:, 4] == IGNORE, :4] for targets, *_ in frames]
    matched = [np.zeros(len(boxes), dtype=bool) for boxes in ground_truth]
    count = sum(map(len, ground_truth))
    if not count:
        return None
    ranked = sorted(
        ((float(score), frame, box) for frame, (_, boxes, scores, labels) in enumerate(frames)
         for box, score in zip(boxes[labels == category], scores[labels == category])),
        key=lambda item: item[0],
        reverse=True,
    )
    outcomes = []
    for _, frame, box in ranked:
        ious = overlap(box, ground_truth[frame])
        ious[matched[frame]] = -1
        if len(ious) and ious.max() >= threshold:
            matched[frame][ious.argmax()] = True
            outcomes.append(1)
        elif not len(ignore[frame]) or overlap(box, ignore[frame]).max() < threshold:
            outcomes.append(0)
    if not outcomes:
        return 0.0
    true_positives = np.cumsum(outcomes)
    recall = true_positives / count
    precision = true_positives / np.arange(1, len(outcomes) + 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    samples = np.searchsorted(recall, np.linspace(0, 1, 101))
    return float(np.append(precision, 0)[samples].mean())


def localization_metrics(frames, score_threshold=0.25):
    count = localized = correct = 0
    for targets, boxes, scores, labels in frames:
        truth = targets[targets[:, 4] >= 0]
        count += len(truth)
        for index in np.argsort(-scores):
            if scores[index] < score_threshold or not len(truth):
                break
            ious = overlap(boxes[index], truth[:, :4])
            match = ious.argmax()
            if ious[match] >= 0.5:
                localized += 1
                correct += int(labels[index] == truth[match, 4])
                truth = np.delete(truth, match, axis=0)
    return {
        "recall50_at_score025": localized / count if count else None,
        "side_accuracy_on_localized_players": correct / localized if localized else None,
    }


@torch.inference_mode()
def validate(model, loader, grid, device, dtype, mean, std, max_batches):
    model.eval()
    width, height = getattr(model, "image_size", DEFAULT_SIZE)
    frames = []
    clips_seen = set()
    for batch, (images, targets, _, clip_keys) in enumerate(loader, 1):
        clips_seen.update(clip_keys)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits, offsets = model(prepare_images(images, device, mean, std))
        for frame_logits, frame_offsets, truth in zip(logits, offsets, targets):
            predicted = detections(frame_logits, frame_offsets, grid, width, height, 0.005, 50)
            frames.append((truth.numpy(), *(tensor.cpu().numpy() for tensor in predicted)))
        if max_batches and batch >= max_batches:
            break
    metrics = {}
    for threshold in (0.5, 0.75):
        for category, side in enumerate(("CT", "T")):
            metrics[f"{side}_AP{int(threshold * 100)}"] = average_precision(frames, category, threshold)
    return {
        "validation_frames": len(frames), "validation_clips": len(clips_seen),
        **metrics, **localization_metrics(frames),
    }


def initialize(device, checkpoint, dtype_name, learning_rate, cudnn_benchmark, dropout=0.0,
               head_type="linear", stride4=False, learned_downsampling=False, prepool=False, extra_csp=False,
               detail_branch="none", shared_classifier=False, p1_depth=1, p1_post_depth=0,
               p2_post_csp=False, p2_post_depth=None):
    cuda = device.type == "cuda"
    if cuda:
        torch.backends.cudnn.benchmark = cudnn_benchmark
        torch.backends.cudnn.benchmark_limit = 10
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    torch.set_num_threads(min(6, os.cpu_count() or 1))
    dtype = None
    if cuda and dtype_name != "fp32":
        dtype = torch.bfloat16 if (
            dtype_name == "bf16" or (dtype_name == "auto" and torch.cuda.is_bf16_supported())
        ) else torch.float16
    model = Detector(dropout=dropout, head_type=head_type, stride4=stride4,
                     learned_downsampling=learned_downsampling, prepool=prepool, extra_csp=extra_csp,
                     detail_branch=detail_branch, shared_classifier=shared_classifier, p1_depth=p1_depth,
                     p1_post_depth=p1_post_depth, p2_post_csp=p2_post_csp, p2_post_depth=p2_post_depth)
    if checkpoint:
        model.backbone.load_pretrained(checkpoint)
    model.to(device=device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(
        [{"params": model.backbone.parameters(), "lr": learning_rate * 0.25},
         {"params": list(model.lateral.parameters()) + list(model.fusion.parameters())
          + list(model.classification.parameters()) + list(model.regression.parameters())
          + list(model.objectness.parameters()) + list(model.downsample.parameters())
          + list(model.prepool.parameters()) + list(model.refinement.parameters())
          + (list(model.detail.parameters()) if model.detail is not None else [])
          + (list(model.p2_post_fusion.parameters()) if model.p2_post_fusion is not None else [])}],
        lr=learning_rate, weight_decay=0.01, fused=cuda,
    )
    scaler = torch.amp.GradScaler(device.type, enabled=dtype == torch.float16)
    return model, optimizer, scaler, dtype


def train_epoch(
    model, loader, optimizer, scaler, grid, device, dtype, mean, std, max_steps, warmup_steps,
    *, deadline=None, clips_seen=None, stop_requested=None, skip_steps=0, save_progress=None,
    composite_seed=None,
):
    model.train()
    image_size = getattr(model, "image_size", DEFAULT_SIZE)
    cuda = device.type == "cuda"
    stats = torch.zeros(2, device=device)
    images_seen = erased = measured_steps = 0
    mosaic_batches = mixup_batches = 0
    started = next_batch_started = time.perf_counter()
    loader_wait = 0.0
    epoch_clips = set()
    completed_pass = True
    if cuda and not warmup_steps:
        torch.cuda.reset_peak_memory_stats(device)
    for step, (images, targets, masked, clip_keys) in enumerate(loader, 1):
        if (deadline is not None and time.perf_counter() >= deadline) or (
            stop_requested is not None and stop_requested()
        ):
            completed_pass = False
            break
        if step <= skip_steps:
            started = next_batch_started = time.perf_counter()
            continue
        if step > warmup_steps:
            loader_wait += time.perf_counter() - next_batch_started
        images = prepare_images(images, device, mean, std)
        targets = targets.to(device, non_blocking=True)
        method = None
        if composite_seed is not None:
            images, targets, method = composite_augment(
                images, targets, random.Random(f"composite/{composite_seed}/{step}"), image_size
            )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device.type, dtype=dtype, enabled=dtype is not None):
            logits, offsets = model(images)
        losses = loss(logits, offsets, targets, grid, image_size,
                      assignment=getattr(model, "assignment", "top3"))
        total = losses[0] + 2 * losses[1]
        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()
        if step == warmup_steps:
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            started = time.perf_counter()
        if step > warmup_steps:
            measured_steps += 1
            images_seen += len(images)
            erased += int(masked.sum())
            mosaic_batches += method == "mosaic"
            mixup_batches += method == "mixup"
            stats += torch.stack([term.detach() for term in losses])
            epoch_clips.update(clip_keys)
        if (deadline is not None or save_progress is not None) and step % 500 == 0:
            if cuda:
                torch.cuda.synchronize(device)
            logged = time.perf_counter()
            classification, regression = (stats / measured_steps).tolist()
            print(json.dumps({
                "event": "progress", "steps_this_pass": skip_steps + measured_steps,
                "frames_this_pass": images_seen, "clips_this_pass": len(epoch_clips),
                "clips_seen": len(clips_seen | epoch_clips),
                "frames_per_second": round(images_seen / (logged - started), 1),
                "focal_loss": classification, "giou_loss": regression,
                "seconds_remaining": None if deadline is None else round(max(0.0, deadline - logged)),
            }), flush=True)
            if save_progress is not None and step % 2500 == 0:
                save_progress(step)
        if max_steps and step >= max_steps + warmup_steps:
            completed_pass = False
            break
        next_batch_started = time.perf_counter()
    if cuda:
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    if not measured_steps and stop_requested is None:
        raise RuntimeError("The dataset did not supply a complete measured batch")
    if not measured_steps and completed_pass and not skip_steps:
        raise RuntimeError("The training split did not supply a complete batch")
    classification, regression = (stats / measured_steps).tolist() if measured_steps else (None, None)
    result = {
        "steps": measured_steps, "frames": images_seen, "masked_frames": erased,
        "mosaic_batches": mosaic_batches, "mixup_batches": mixup_batches,
        "clips_this_pass": len(epoch_clips), "completed_pass": completed_pass,
        "frames_per_second": round(images_seen / elapsed, 1) if elapsed else 0,
        "loader_wait_ms_per_step": round(1000 * loader_wait / measured_steps, 2) if measured_steps else 0,
        "focal_loss": classification, "giou_loss": regression,
    }
    if cuda:
        result["peak_allocated_mib"] = round(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        result["peak_reserved_mib"] = round(torch.cuda.max_memory_reserved(device) / (1024 ** 2))
    if clips_seen is not None:
        clips_seen.update(epoch_clips)
    return result


def save_checkpoint(path, model, optimizer, scaler, epoch, steps_in_epoch=0, sampler=None):
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        torch.save({
            "model": model.state_dict(), "head_type": model.head_type, "optimizer": optimizer.state_dict(),
            "stride4": 4 in model.strides,
            "image_size": getattr(model, "image_size", DEFAULT_SIZE),
            "assignment": getattr(model, "assignment", "top3"),
            "learned_downsampling": bool(model.downsample),
            "prepool": bool(model.prepool),
            "extra_csp": bool(model.refinement),
            "detail_branch": model.detail_branch,
            "shared_classifier": model.shared_classifier,
            "p1_depth": model.p1_depth,
            "p1_post_depth": model.p1_post_depth,
            "p2_post_csp": model.p2_post_fusion is not None,
            "p2_post_depth": model.p2_post_depth,
            "scaler": scaler.state_dict(), "epoch": epoch,
            "steps_in_epoch": steps_in_epoch, "sampler": sampler,
        }, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/counterstrike-1k"))
    parser.add_argument("--pretrained", type=Path, help=f"CSPNeXt-Tiny checkpoint from {CHECKPOINT_URL}")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--precision", choices=("auto", "bf16", "fp16", "fp32"), default="fp16")
    parser.add_argument("--batch", type=int, default=24)
    parser.add_argument("--workers", type=int, help="decoder threads (16 global, 6 buffered)")
    parser.add_argument("--frame-stride", type=int, default=1, help="training frame stride (default 1)")
    parser.add_argument("--global-shuffle", action=argparse.BooleanOptionalAction,
                        help="permute all retained frame IDs each epoch (default for stride 1 without masking)")
    parser.add_argument("--window-batches", type=int,
                        help="global shuffle window (up to 105000 frames on disk, 58000 native, or 32 RAM batches)")
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--shuffle-scratch", type=Path,
                       help="rolling disk cache directory (default output directory, up to 164.5 GB)")
    cache.add_argument("--ram-only", action="store_true", help="keep the shuffle window in RAM")
    parser.add_argument("--validation-stride", type=int, default=16)
    parser.add_argument("--validation-batches", type=int, default=16, help="0 evaluates every sampled frame")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--steps-per-epoch", type=int, default=0, help="0 traverses the training split")
    parser.add_argument("--training-minutes", type=float, default=0, help="stop training at this time limit, then validate")
    parser.add_argument("--continuous", action="store_true", help="train until SIGINT or SIGTERM, saving checkpoints")
    parser.add_argument("--benchmark-steps", type=int, default=0)
    parser.add_argument("--warmup-steps", type=int, default=8, help="benchmark only")
    parser.add_argument("--cudnn-benchmark", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--erase-probability", type=float, default=0.0, help="masking probability (default 0)")
    parser.add_argument("--dropout", type=float, default=0.0, help="channel dropout before the detection heads")
    parser.add_argument("--assignment", choices=ASSIGNMENTS,
                        help="top3 by default. Balanced top-K modes split three units of weight "
                             "across each player's selected cells")
    parser.add_argument("--native-resolution", action=argparse.BooleanOptionalAction,
                        help="use 1280×720 replay frames padded to 1280×736 (inferred on resume)")
    parser.add_argument("--stride-4", action=argparse.BooleanOptionalAction, default=None,
                        help="include the stride-4 detection level (inferred on resume)")
    parser.add_argument("--p1-depth", type=int, help="residual CSP blocks on stride 2 before fusion (default 1)")
    parser.add_argument("--p1-post-depth", type=int, help="residual CSP blocks after stride-2 fusion (default 0)")
    p2 = parser.add_mutually_exclusive_group()
    p2.add_argument("--p2-post-csp", action=argparse.BooleanOptionalAction,
                    help="enable one residual CSP block after stride-4 fusion")
    p2.add_argument("--p2-post-depth", type=int, help="number of residual CSP blocks after stride-4 fusion")
    parser.add_argument("--shared-classifier", action=argparse.BooleanOptionalAction,
                        help="use one CT/T classifier across all scales, with a P1 adapter for stride 2")
    parser.add_argument("--detail-branch", choices=("none", "stride1", "stride2"),
                        help="add a stride-1 feature branch or a stride-2 detection head to a stride-4 model")
    parser.add_argument("--extra-csp", action=argparse.BooleanOptionalAction,
                        help="refine projected stride 4 and 8 maps with two residual CSP blocks before fusion")
    parser.add_argument("--learned-downsampling", action=argparse.BooleanOptionalAction,
                        help="learn per-channel fusion downsampling kernels initialized to average pooling")
    parser.add_argument("--prepool", action=argparse.BooleanOptionalAction,
                        help="share one identity-initialized 3x3 depthwise filter per source before downsampling")
    parser.add_argument("--head-type", choices=HEAD_TYPES,
                        help="linear projections (default), MLPs for both tasks (mlp), classification "
                             "MLP with linear boxes (cls-mlp) or depthwise boxes (cls-mlp-box-dw). "
                             "Use objectness for separate player and team heads with depthwise boxes. "
                             "Inferred on resume.")
    parser.add_argument("--saturation-jitter", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--composite-augmentation-epochs", type=int, default=0,
                        help="apply Mosaic or MixUp during this many initial epochs")
    parser.add_argument("--masked-clips-only", action="store_true")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    supports_global = args.frame_stride == 1 and args.erase_probability == 0
    if args.global_shuffle and not supports_global:
        parser.error("global shuffle requires --frame-stride 1 --erase-probability 0")
    if args.global_shuffle is None and (not args.resume or not supports_global or args.shuffle_scratch):
        args.global_shuffle = supports_global
    if args.window_batches is not None and args.window_batches < 1:
        parser.error("window-batches must be positive")
    if args.shuffle_scratch and not args.global_shuffle:
        parser.error("shuffle-scratch requires global shuffling")
    if args.batch < 1 or (args.workers is not None and args.workers < 0) or min(args.frame_stride, args.validation_stride) < 1:
        parser.error("batch and strides must be positive and workers must be nonnegative")
    if args.epochs < 1 or args.learning_rate <= 0 or min(
        args.steps_per_epoch, args.benchmark_steps, args.warmup_steps, args.validation_batches
    ) < 0:
        parser.error("epochs and learning rate must be positive and step limits must be nonnegative")
    if not np.isfinite(args.training_minutes) or args.training_minutes < 0:
        parser.error("training-minutes must be finite and nonnegative")
    if args.training_minutes and args.benchmark_steps:
        parser.error("training-minutes applies to training runs")
    if args.continuous and (args.training_minutes or args.benchmark_steps or args.steps_per_epoch):
        parser.error("continuous mode traverses the training split until interrupted")
    if not 0 <= args.erase_probability <= 1:
        parser.error("erase probability must be between 0 and 1")
    if not 0 <= args.dropout < 1:
        parser.error("dropout must be in [0, 1)")
    if args.composite_augmentation_epochs < 0 or (args.composite_augmentation_epochs and args.batch < 4):
        parser.error("composite augmentation requires a nonnegative epoch count and a batch of at least four")
    if not args.pretrained and not args.resume:
        parser.error("provide --pretrained with the CSPNeXt-Tiny checkpoint or --resume")
    if not args.output and not args.benchmark_steps:
        parser.error("provide --output for the completed epoch checkpoint")
    if args.output and args.output.exists() and (
        not args.resume or args.output.resolve() != args.resume.resolve()
    ):
        parser.error("output exists; use a new path or resume that checkpoint")
    return args


def configure_loader(args, partial_sampler=None):
    """Resolve cache defaults after identifying the sampler for a partial resume."""
    if args.global_shuffle is None:
        args.global_shuffle = partial_sampler is None or partial_sampler.get("frame_shuffle") == "global"
    if args.workers is None:
        args.workers = (partial_sampler or {}).get("workers", 16 if args.global_shuffle else 6)
    if not args.global_shuffle:
        return
    if not args.ram_only and args.shuffle_scratch is None:
        args.shuffle_scratch = args.output.parent if args.output else Path.cwd()
    if args.window_batches is None:
        frame_limit = 58_000 if args.native_resolution else 105_000
        args.window_batches = 32 if args.ram_only else max(1, frame_limit // args.batch)


def main():
    args = arguments()
    stopped = False

    def request_stop(_signum, _frame):
        nonlocal stopped
        stopped = True

    if args.continuous:
        signal.signal(signal.SIGINT, request_stop)
        signal.signal(signal.SIGTERM, request_stop)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this process. Check NVIDIA device access.")
    head_type = args.head_type or "linear"
    stride4 = bool(args.stride_4)
    learned_downsampling = bool(args.learned_downsampling)
    prepool = bool(args.prepool)
    extra_csp = bool(args.extra_csp)
    detail_branch = args.detail_branch or "none"
    shared_classifier = bool(args.shared_classifier)
    p1_depth = 1 if args.p1_depth is None else args.p1_depth
    p1_post_depth = args.p1_post_depth or 0
    p2_post_depth = args.p2_post_depth if args.p2_post_csp is None else int(args.p2_post_csp)
    if args.resume:
        saved = torch.load(args.resume, map_location="cpu", weights_only=True)
        if args.native_resolution is None:
            args.native_resolution = tuple(saved.get("image_size", DEFAULT_SIZE)) == NATIVE_SIZE
        stride4 = saved.get("stride4", False)
        learned_downsampling = saved.get("learned_downsampling", False)
        prepool = saved.get("prepool", False)
        extra_csp = saved.get("extra_csp", False)
        detail_branch = saved.get("detail_branch", "none")
        shared_classifier = saved.get("shared_classifier", False)
        p1_depth = saved.get("p1_depth", 1)
        p1_post_depth = saved.get("p1_post_depth", 0)
        saved_depth = saved.get("p2_post_depth", int(saved.get("p2_post_csp", False)))
        if p2_post_depth is not None and p2_post_depth != saved_depth:
            raise ValueError("Requested P2 refinement conflicts with the checkpoint")
        p2_post_depth = saved_depth
        if args.p1_post_depth is not None and args.p1_post_depth != p1_post_depth:
            raise ValueError("Requested P1 post-fusion depth conflicts with the checkpoint")
        if args.p1_depth is not None and args.p1_depth != p1_depth:
            raise ValueError("Requested P1 depth conflicts with the checkpoint")
        if args.shared_classifier is not None and args.shared_classifier != shared_classifier:
            raise ValueError("Requested classifier sharing conflicts with the checkpoint")
        if args.detail_branch is not None and args.detail_branch != detail_branch:
            raise ValueError("Requested detail branch conflicts with the checkpoint")
        if args.extra_csp is not None and args.extra_csp != extra_csp:
            raise ValueError("Requested CSP refinement conflicts with the checkpoint")
        if args.prepool is not None and args.prepool != prepool:
            raise ValueError("Requested pre-pooling filter conflicts with the checkpoint")
        if args.learned_downsampling is not None and args.learned_downsampling != learned_downsampling:
            raise ValueError("Requested downsampling conflicts with the checkpoint")
        if args.stride_4 is not None and args.stride_4 != stride4:
            raise ValueError("Requested stride-4 setting conflicts with the checkpoint")
        head_type = saved.get("head_type", "linear")
        if args.head_type and args.head_type != head_type:
            raise ValueError(f"Checkpoint uses {head_type} heads, requested {args.head_type}")
    model, optimizer, scaler, dtype = initialize(
        device, args.pretrained, args.precision, args.learning_rate, args.cudnn_benchmark,
        args.dropout, head_type=head_type, stride4=stride4,
        learned_downsampling=learned_downsampling, prepool=prepool, extra_csp=extra_csp,
        detail_branch=detail_branch, shared_classifier=shared_classifier, p1_depth=p1_depth,
        p1_post_depth=p1_post_depth, p2_post_depth=p2_post_depth,
    )
    mean = torch.tensor([123.675, 116.28, 103.53], device=device)[None, :, None, None]
    std = torch.tensor([58.395, 57.12, 57.375], device=device)[None, :, None, None]
    model.image_size = NATIVE_SIZE if args.native_resolution else DEFAULT_SIZE
    model.assignment = args.assignment or (saved.get("assignment", "top3") if args.resume else "top3")
    if (args.native_resolution or detail_branch != "none" or p2_post_depth) and device.type == "cuda":
        enable_activation_checkpointing(model)
    start_epoch = skip_steps = 0
    saved_sampler = None
    if args.resume:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scaler.load_state_dict(saved["scaler"])
        start_epoch = saved["epoch"]
        skip_steps = saved.get("steps_in_epoch", 0)
        saved_sampler = saved.get("sampler")
    configure_loader(args, saved_sampler if skip_steps else None)
    train_clips = load_clips(args.data, "train", masked_only=args.masked_clips_only)
    if args.erase_probability and not any(clip.mask for clip in train_clips):
        raise ValueError("Masking is enabled but the selected training clips have no mask files")
    train = ReplayFrames(
        train_clips, args.frame_stride, True, args.erase_probability, args.seed,
        saturation_jitter=args.saturation_jitter, image_size=model.image_size,
    )
    grid = make_grid(train.padded_height, train.width, device, model.strides)
    train.epoch = start_epoch
    sampler = {
        "batch": args.batch, "workers": args.workers, "frame_stride": args.frame_stride,
        "seed": args.seed, "erase_probability": args.erase_probability,
        "clips": [(clip.key, clip.video_frame_count) for clip in train_clips],
    }
    if model.assignment != "top3":
        sampler["assignment"] = model.assignment
    if args.native_resolution:
        sampler["image_size"] = model.image_size
    if args.dropout:
        sampler["dropout"] = args.dropout
    if not args.saturation_jitter:
        sampler["saturation_jitter"] = False
    if args.composite_augmentation_epochs:
        sampler["composite_augmentation_epochs"] = args.composite_augmentation_epochs
    legacy_resume = bool(skip_steps and saved_sampler == sampler)
    train.shuffle_from_epoch = start_epoch + int(legacy_resume)
    if args.global_shuffle:
        sampler["frame_shuffle"] = "global"
    elif not legacy_resume:
        sampler["frame_shuffle"] = 1
    if skip_steps and (not args.continuous or saved_sampler != sampler):
        raise ValueError("Resuming a partial pass requires continuous mode and the same sampler")
    cuda = device.type == "cuda"
    if args.global_shuffle:
        limit = args.steps_per_epoch
        if args.benchmark_steps:
            limit = args.benchmark_steps + args.warmup_steps
        loader = GlobalBatchLoader(train, args.batch, args.workers, args.window_batches,
                                   args.shuffle_scratch, pin_memory=cuda, max_batches=limit)
    else:
        loader = build_loader(train, args.batch, args.workers, cuda, training=True)
    print(json.dumps({
        "device": torch.cuda.get_device_name(device) if cuda else str(device),
        "precision": str(dtype or torch.float32), "batch": args.batch, "workers": args.workers,
        "train_clips": len(train_clips), "mask_clips": sum(clip.mask is not None for clip in train_clips),
        "frame_stride": args.frame_stride, "training_minutes": args.training_minutes,
        "global_shuffle": args.global_shuffle,
        "strides": model.strides, "image_size": model.image_size,
        "assignment": model.assignment,
        "learned_downsampling": learned_downsampling,
        "prepool": prepool,
        "extra_csp": extra_csp,
        "detail_branch": detail_branch,
        "shared_classifier": shared_classifier,
        "p1_depth": p1_depth,
        "p1_post_depth": p1_post_depth,
        "p2_post_csp": bool(model.p2_post_depth), "p2_post_depth": model.p2_post_depth,
        "window_batches": args.window_batches if args.global_shuffle else None,
        "shuffle_scratch": str(args.shuffle_scratch) if args.shuffle_scratch else None,
        "continuous": args.continuous, "start_epoch": start_epoch,
        "head_type": head_type, "dropout": args.dropout, "erase_probability": args.erase_probability,
        "saturation_jitter": args.saturation_jitter,
        "composite_augmentation_epochs": args.composite_augmentation_epochs,
    }), flush=True)
    if args.benchmark_steps:
        result = train_epoch(
            model, loader, optimizer, scaler, grid, device, dtype, mean, std,
            args.benchmark_steps, args.warmup_steps,
            composite_seed=args.seed + start_epoch if start_epoch < args.composite_augmentation_epochs else None,
        )
        print(json.dumps(result), flush=True)
        return

    validation = ReplayFrames(load_clips(args.data, "val"), args.validation_stride, seed=args.seed,
                              image_size=model.image_size)
    validation_loader = build_loader(validation, args.batch, min(args.workers, 4), cuda, training=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    training_start = time.perf_counter()
    deadline = training_start + args.training_minutes * 60 if args.training_minutes else None
    clips_seen = set()
    epochs = count(start_epoch) if args.continuous else range(start_epoch, start_epoch + args.epochs)
    for epoch in epochs:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        if not args.global_shuffle and epoch >= train.shuffle_from_epoch:
            sampler["frame_shuffle"] = 1
        def save_progress(step):
            save_checkpoint(args.output, model, optimizer, scaler, epoch, step, sampler)
            print(json.dumps({"event": "checkpoint", "epoch": epoch + 1, "steps_in_epoch": step}), flush=True)

        training = train_epoch(
            model, loader, optimizer, scaler, grid, device, dtype, mean, std, args.steps_per_epoch, 0,
            deadline=deadline, clips_seen=clips_seen,
            stop_requested=(lambda: stopped) if args.continuous else None,
            skip_steps=skip_steps, save_progress=save_progress if args.continuous else None,
            composite_seed=args.seed + epoch if epoch < args.composite_augmentation_epochs else None,
        )
        if args.continuous and not training["completed_pass"]:
            save_checkpoint(args.output, model, optimizer, scaler, epoch, skip_steps + training["steps"], sampler)
        else:
            save_checkpoint(args.output, model, optimizer, scaler, epoch + 1)
        skip_steps = 0
        evaluation = {}
        if deadline is None and not stopped:
            evaluation = validate(model, validation_loader, grid, device, dtype, mean, std, args.validation_batches)
        print(json.dumps({
            "epoch": epoch + 1, "clips_seen": len(clips_seen), **training, **evaluation,
        }), flush=True)
        if stopped:
            break

    if deadline is not None or stopped:
        elapsed = time.perf_counter() - training_start
        del loader
        evaluation = validate(model, validation_loader, grid, device, dtype, mean, std, args.validation_batches)
        print(json.dumps({
            "event": "validation", "training_seconds": round(elapsed, 1),
            "clips_seen": len(clips_seen), **evaluation,
        }), flush=True)
    if stopped:
        print(json.dumps({"event": "stopped", "checkpoint": str(args.output)}), flush=True)


if __name__ == "__main__":
    main()
