import csv
import random
from dataclasses import dataclass
from itertools import islice
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

WIDTH, HEIGHT, PADDED_HEIGHT = 960, 540, 544
DEFAULT_SIZE = (WIDTH, HEIGHT)
NATIVE_SIZE = (1280, 720)
SIDE_IDS = {"CT": 0, "T": 1}
MAX_PLAYERS = 10
IGNORE, EMPTY = -2, -1
RETAINED_INDEX = "retained_frames.parquet"


@dataclass(frozen=True)
class Clip:
    key: str
    rgb: Path
    boxes: Path
    mask: Path | None
    round_index: int
    pov_index: int
    side: int
    frame_count: int
    first_tick: int
    tick_stride: int
    mask_ids: dict[int, int]
    retained_frames: np.ndarray | None = None

    @property
    def video_frame_count(self):
        if self.retained_frames is None:
            return self.frame_count
        return len(self.retained_frames)


def load_retained_index(directory):
    path = directory / RETAINED_INDEX
    if not path.is_file():
        return None
    table = pq.read_table(path, columns=["sample_key", "frame_idx"])
    grouped = {}
    for key, index in zip(table["sample_key"].to_pylist(), table["frame_idx"].to_numpy()):
        grouped.setdefault(key, []).append(index)
    frames_by_clip = {}
    for key, indices in grouped.items():
        frames = np.asarray(indices, dtype=np.int64)
        if frames[0] < 0 or (np.diff(frames) <= 0).any():
            raise ValueError(f"Invalid retained frame order for {key} in {path}")
        frames_by_clip[key] = frames
    return frames_by_clip


def load_clips(root, split, masked_only=False):
    with (root / "paired_matches.csv").open(newline="") as file:
        matches = [row for row in csv.DictReader(file) if row["split"] == split]
    manifest = pq.read_table(
        root / "metadata/clips.parquet",
        columns=[
            "match_id", "round_idx", "pov_idx", "sample_key", "player_id", "team_side",
            "num_frames", "frame0_tick", "frame_tick_stride",
        ],
        filters=[("match_id", "in", [match["match_id"] for match in matches])],
    ).to_pylist()
    rows = {row["sample_key"]: row for row in manifest}
    mask_ids = {}
    for row in manifest:
        round_key = row["match_id"], row["round_idx"]
        mask_ids.setdefault(round_key, {})[row["player_id"]] = row["pov_idx"] + 2

    clips = []
    for match in matches:
        directory = root / match["rgb_dir"]
        rgb_paths = sorted(directory.glob("*.rgb.mp4"))
        retained = load_retained_index(directory)
        if retained is not None and set(retained) != {path.name.removesuffix(".rgb.mp4") for path in rgb_paths}:
            raise ValueError(f"Retained frame index does not match the videos in {directory}")
        for rgb in rgb_paths:
            key = rgb.name.removesuffix(".rgb.mp4")
            if key not in rows:
                raise ValueError(f"Missing team metadata for {key}")
            row = rows[key]
            mask_path = root / "masks" / f"{key}.masks.mkv"
            mask = mask_path if mask_path.is_file() else None
            if masked_only and mask is None:
                continue
            stored = None if retained is None else retained[key]
            if stored is not None and stored[-1] >= row["num_frames"]:
                raise ValueError(f"Retained frame index exceeds the source frame count for {key}")
            clips.append(Clip(
                key, rgb, root / match["bbox_path"], mask, row["round_idx"], row["pov_idx"],
                SIDE_IDS[row["team_side"]], row["num_frames"], row["frame0_tick"],
                row["frame_tick_stride"], mask_ids[(match["match_id"], row["round_idx"])],
                stored,
            ))
    if not clips:
        raise ValueError(f"No {split} clips match the dataset selection")
    return clips


def open_video(path, grayscale=False):
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 1])
    if not cap.isOpened():
        raise RuntimeError(f"Could not open {path}")
    if grayscale:
        cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
    return cap


def frame_annotations(clip, stride, phase):
    table = pq.read_table(
        clip.boxes,
        columns=["frame_idx", "tick", "camera_known", "players"],
        filters=[("round_idx", "=", clip.round_index), ("pov_idx", "=", clip.pov_index)],
        use_threads=False,
    )
    frame_index = table["frame_idx"].to_numpy()
    if (
        len(frame_index) != clip.frame_count
        or not np.array_equal(np.sort(frame_index), np.arange(clip.frame_count))
        or not np.array_equal(table["tick"].to_numpy(), clip.first_tick + frame_index * clip.tick_stride)
    ):
        raise ValueError(f"Frame or tick alignment failed for {clip.key}")
    if clip.retained_frames is None:
        selected = frame_index % stride == phase
    else:
        selected = np.isin(frame_index, clip.retained_frames[phase::stride])
    keep = pc.and_(table["camera_known"], pa.array(selected))
    return table.filter(keep).sort_by("frame_idx").to_pylist()


def frame_targets(players, clip, affine, height, width):
    targets = np.zeros((MAX_PLAYERS, 5), dtype=np.float32)
    targets[:, 4] = EMPTY
    mask_ids = np.zeros(MAX_PLAYERS, dtype=np.uint8)
    used = 0
    for player in players:
        if not player["visible"] and not player["smoke_possible"]:
            continue
        if player["bbox"] is None:
            continue
        x1, y1, x2, y2 = player["bbox"]
        x1, x2 = sorted((affine[0, 0] * x1 + affine[0, 2], affine[0, 0] * x2 + affine[0, 2]))
        y1, y2 = affine[1, 1] * y1 + affine[1, 2], affine[1, 1] * y2 + affine[1, 2]
        x1, y1, x2, y2 = max(x1, 0), max(y1, 0), min(x2, width), min(y2, height)
        if x1 >= x2 or y1 >= y2:
            continue
        relation = player["relation"]
        if relation not in ("teammate", "enemy"):
            raise ValueError(f"Unexpected team relation {relation!r} for {clip.key}")
        side = clip.side if relation == "teammate" else 1 - clip.side
        if player["smoke_possible"]:
            side = IGNORE
        targets[used] = (x1, y1, x2, y2, side)
        mask_ids[used] = clip.mask_ids.get(player["player_id"], 0)
        used += 1
    return targets, mask_ids


def random_erase(image, mask, targets, ids, rng):
    """Cover 10–35% of one visible player without covering other players."""
    candidates = np.flatnonzero((targets[:, 4] >= 0) & (ids != 0))
    rng.shuffle(candidates)
    for index in candidates:
        x1, y1, x2, y2 = targets[index, :4]
        x1, y1, x2, y2 = int(np.ceil(x1)), int(np.ceil(y1)), int(x2), int(y2)
        width, height = x2 - x1, y2 - y1
        if min(width, height) < 12:
            continue
        crop = mask[y1:y2, x1:x2]
        body = crop == ids[index]
        area = int(body.sum())
        if area < max(120, 0.22 * width * height):
            continue
        ys, xs = np.nonzero(body)
        for _ in range(10):
            center = rng.randrange(len(xs))
            w, h = round(width * rng.uniform(0.25, 0.65)), round(height * rng.uniform(0.2, 0.55))
            left = min(max(int(xs[center]) - w // 2, 0), width - w)
            top = min(max(int(ys[center]) - h // 2, 0), height - h)
            bottom, right = top + h, left + w
            removed = body[top:bottom, left:right].sum()
            patch = crop[top:bottom, left:right]
            if 0.10 * area <= removed <= 0.35 * area and not np.any(
                (patch >= 2) & (patch <= 11) & (patch != ids[index])
            ):
                y, x = top + y1, left + x1
                image[y:y+h, x:x+w] = tuple(rng.randint(45, 185) for _ in range(3))
                return True
    return False


class ReplayFrames(IterableDataset):
    def __init__(
        self, clips, frame_stride=8, training=False, erase_probability=0.0, seed=42,
        interleave=None, *, saturation_jitter=True, image_size=DEFAULT_SIZE,
    ):
        self.width, self.height = image_size
        self.padded_height = (self.height + 31) // 32 * 32
        self.clips = clips
        self.frame_stride = frame_stride
        self.training = training
        self.erase_probability = erase_probability
        self.seed = seed
        self.interleave = interleave
        self.saturation_jitter = saturation_jitter
        self.epoch = 0
        self.shuffle_from_epoch = 0

    def __iter__(self):
        cv2.setNumThreads(1)
        worker = get_worker_info()
        worker_id, worker_count = (worker.id, worker.num_workers) if worker else (0, 1)
        order = list(self.clips)
        shuffle_frames = self.training and self.epoch >= self.shuffle_from_epoch
        epoch_seed = self.seed + self.epoch
        self.epoch += int(self.training)
        random.Random(epoch_seed).shuffle(order)
        assigned_clips = iter(order[worker_id::worker_count])
        if shuffle_frames:
            yield from self.shuffled_frames(assigned_clips, epoch_seed, worker_id)
            return
        while group := list(islice(assigned_clips, self.interleave or 4)):
            streams = [self.read_clip(clip, epoch_seed) for clip in group]
            try:
                while streams:
                    active = []
                    for stream in streams:
                        sample = next(stream, None)
                        if sample is not None:
                            active.append(stream)
                            yield sample
                    streams = active
            finally:
                for stream in streams:
                    stream.close()

    def shuffled_frames(self, clips, epoch_seed, worker_id):
        rng = random.Random(f"frame-order/{epoch_seed}/{worker_id}")
        streams = [self.read_clip(clip, epoch_seed) for clip in islice(clips, self.interleave or 12)]
        try:
            while streams:
                buffered = []
                for _ in range(4):
                    active = []
                    for stream in streams:
                        sample = next(stream, None)
                        if sample is not None:
                            buffered.append(sample)
                            active.append(stream)
                        elif (clip := next(clips, None)) is not None:
                            active.append(self.read_clip(clip, epoch_seed))
                    streams = active
                rng.shuffle(buffered)
                yield from buffered
        finally:
            for stream in streams:
                stream.close()

    def read_clip(self, clip, epoch_seed, *, positions=None):
        rng = random.Random(f"{epoch_seed}/{clip.key}")
        erase_rng = random.Random(f"erase/{epoch_seed}/{clip.key}")
        saturation_rng = random.Random(f"saturation/{epoch_seed}/{clip.key}")
        phase = self.sample_phase(clip, epoch_seed, rng)
        annotations = frame_annotations(clip, self.frame_stride, phase)
        if positions is not None:
            if self.frame_stride != 1 or self.erase_probability or clip.retained_frames is None:
                raise ValueError("Selective replay requires curated stride-one clips without masking")
            if len(annotations) != len(clip.retained_frames):
                raise ValueError(f"Incomplete annotations for {clip.key}")
        video = open_video(clip.rgb)
        mask_video = None
        try:
            if self.erase_probability and clip.mask:
                mask_video = open_video(clip.mask, grayscale=True)
                if round(mask_video.get(cv2.CAP_PROP_FRAME_COUNT)) != clip.frame_count:
                    raise ValueError(f"Mask and RGB frame counts differ for {clip.key}")
            if round(video.get(cv2.CAP_PROP_FRAME_COUNT)) != clip.video_frame_count:
                raise ValueError(f"RGB and metadata frame counts differ for {clip.key}")
            previous_video = previous_mask = -1
            indices = range(len(annotations)) if positions is None else positions
            for index in indices:
                if positions is not None and self.training:
                    # Discard augmentation draws for skipped frames so that decoding order
                    # and the prefetch window have no effect on any frame's transform.
                    for _ in range(index - previous_video - 1):
                        self.draw_transform(rng, saturation_rng)
                row = annotations[index]
                frame = row["frame_idx"]
                if positions is not None and frame != clip.retained_frames[index]:
                    raise ValueError(f"Frame index mismatch in {clip.key}")
                video_frame = frame
                if clip.retained_frames is not None:
                    video_frame = int(np.searchsorted(clip.retained_frames, frame))
                for _ in range(previous_video + 1, video_frame + 1):
                    if not video.grab():
                        raise RuntimeError(f"Could not read frame {frame} of {clip.key}")
                previous_video = video_frame
                ok, bgr = video.retrieve()
                if not ok:
                    raise RuntimeError(f"Could not decode frame {frame} of {clip.key}")
                source_height, source_width = bgr.shape[:2]
                sx, sy = self.width / source_width, self.height / source_height
                dx = dy = 0.0
                if self.training:
                    zoom, shift_x, shift_y, flip, contrast, brightness, saturation = self.draw_transform(
                        rng, saturation_rng
                    )
                    sx *= zoom
                    sy *= zoom
                    dx = (1 - zoom) * self.width / 2 + shift_x * self.width
                    dy = (1 - zoom) * self.height / 2 + shift_y * self.height
                    if flip:
                        sx = -sx
                        dx = self.width - dx
                # Box coordinates are pixel edges. OpenCV maps pixel centers.
                affine = np.array([[sx, 0, dx], [0, sy, dy]], dtype=np.float32)
                pixel_affine = affine.copy()
                pixel_affine[0, 2] += (sx - 1) / 2
                pixel_affine[1, 2] += (sy - 1) / 2
                targets, ids = frame_targets(row["players"], clip, affine, self.height, self.width)
                resized = cv2.warpAffine(bgr, pixel_affine, (self.width, self.height), borderValue=(114,) * 3)
                if self.training:
                    lookup = np.clip(np.arange(256) * contrast + brightness, 0, 255).astype(np.uint8)
                    resized = cv2.LUT(resized, lookup)
                if self.training and self.saturation_jitter:
                    hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)
                    lookup = np.clip(np.rint(np.arange(256) * saturation), 0, 255).astype(np.uint8)
                    hsv[:, :, 1] = cv2.LUT(hsv[:, :, 1], lookup)
                    cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR, dst=resized)
                erased = False
                if mask_video is not None and erase_rng.random() < self.erase_probability:
                    for _ in range(previous_mask + 1, frame + 1):
                        if not mask_video.grab():
                            raise RuntimeError(f"Could not read mask frame {frame} of {clip.key}")
                    previous_mask = frame
                    ok, mask = mask_video.retrieve()
                    if not ok or mask.ndim != 2 or mask.shape != (source_height, source_width):
                        raise RuntimeError(f"Invalid instance mask at frame {frame} in {clip.key}")
                    mask = cv2.warpAffine(mask, pixel_affine, (self.width, self.height), flags=cv2.INTER_NEAREST)
                    erased = random_erase(resized, mask, targets, ids, erase_rng)
                canvas = np.full((self.padded_height, self.width, 3), 114, dtype=np.uint8)
                cv2.cvtColor(resized, cv2.COLOR_BGR2RGB, dst=canvas[:self.height])
                yield torch.from_numpy(canvas), torch.from_numpy(targets), erased, clip.key
        finally:
            video.release()
            if mask_video is not None:
                mask_video.release()

    def draw_transform(self, rng, saturation_rng):
        return (
            rng.uniform(0.9, 1.1), rng.uniform(-0.04, 0.04), rng.uniform(-0.04, 0.04),
            rng.random() < 0.5, rng.uniform(0.9, 1.1), rng.uniform(-12, 12),
            saturation_rng.uniform(0.9, 1.1) if self.saturation_jitter else 1.0,
        )

    def sample_phase(self, clip, epoch_seed, rng):
        if not self.training:
            return 0
        if clip.retained_frames is None:
            return rng.randrange(self.frame_stride)
        start = random.Random(f"phase/{self.seed}/{clip.key}").randrange(self.frame_stride)
        return (start + epoch_seed - self.seed) % self.frame_stride
