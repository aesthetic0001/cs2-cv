"""Build and apply a per-map 80/20 training-frame subset."""

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import ctypes
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data import RETAINED_INDEX, load_clips

INDEX_MARK = b"cs2_retained_index_sha256"
SOURCE_WIDTH, SOURCE_HEIGHT = 1280, 720
FPS = 32


@dataclass(frozen=True)
class MatchPlan:
    info: dict
    clips: tuple
    index: pa.Table

    @property
    def match_id(self):
        return self.info["match_id"]

    @property
    def fingerprint(self):
        digest = sha256()
        for row in self.index.to_batches(max_chunksize=65536):
            digest.update(row.serialize().to_pybytes())
        return digest.hexdigest()

    def by_clip(self):
        indices = self.index["frame_idx"].to_numpy()
        starts = np.flatnonzero(
            np.r_[True, self.index["sample_key"].to_numpy()[1:] != self.index["sample_key"].to_numpy()[:-1]]
        )
        return {
            self.index["sample_key"][int(begin)].as_py(): indices[begin:end]
            for begin, end in zip(starts, np.r_[starts[1:], len(indices)])
        }


def frame_classes(table):
    camera = table["camera_known"].combine_chunks().to_numpy(zero_copy_only=False)
    players = table["players"].combine_chunks()
    expanded = players.flatten()
    boxes = expanded.field("bbox").values.to_numpy(zero_copy_only=False).reshape(-1, 4)
    x1, y1, x2, y2 = boxes.T
    valid = (
        (x2 > x1) & (y2 > y1) & (x2 > 0) & (y2 > 0)
        & (x1 < SOURCE_WIDTH) & (y1 < SOURCE_HEIGHT)
    )
    parent = players.value_parent_indices().to_numpy()
    visible = expanded.field("visible").to_numpy(zero_copy_only=False)
    smoke = expanded.field("smoke_possible").to_numpy(zero_copy_only=False)
    los = expanded.field("line_of_sight").to_numpy(zero_copy_only=False)
    pos = camera & np.bincount(parent[valid & visible & ~smoke], minlength=len(camera)).astype(bool)
    uncertain = np.bincount(parent[valid & los & smoke], minlength=len(camera)).astype(bool)
    neg = camera & ~pos & ~uncertain
    return pos, neg


def build_plan(root, seed, *, existing_counts=None, selected_rounds=None, eligible_frames=None):
    with (root / "paired_matches.csv").open(newline="") as file:
        matches = [row for row in csv.DictReader(file) if row["split"] == "train"]
    clips_by_match = defaultdict(list)
    for clip in load_clips(root, "train"):
        clips_by_match[clip.rgb.parent.name.removeprefix("match=")].append(clip)

    rows_by_map = defaultdict(list)
    for match in matches:
        clips = clips_by_match[match["match_id"]]
        table = pq.read_table(
            root / match["bbox_path"],
            columns=["round_idx", "pov_idx", "frame_idx", "tick", "camera_known", "players"],
        ).sort_by([("round_idx", "ascending"), ("pov_idx", "ascending"), ("frame_idx", "ascending")])
        rounds, povs, indices, ticks = (
            table[name].to_numpy() for name in ("round_idx", "pov_idx", "frame_idx", "tick")
        )
        starts = np.flatnonzero(np.r_[True, (rounds[1:] != rounds[:-1]) | (povs[1:] != povs[:-1])])
        boundaries = {(rounds[i], povs[i]): (i, j) for i, j in zip(starts, np.r_[starts[1:], len(table)])}
        pos, neg = frame_classes(table)
        for clip in clips:
            if selected_rounds is not None and clip.round_index not in selected_rounds[match["match_id"]]:
                continue
            begin, end = boundaries[(clip.round_index, clip.pov_index)]
            frames = indices[begin:end]
            if (
                len(frames) != clip.frame_count
                or not np.array_equal(frames, np.arange(clip.frame_count))
                or not np.array_equal(ticks[begin:end], clip.first_tick + frames * clip.tick_stride)
            ):
                raise ValueError(f"Source annotations do not align with {clip.key}")
            included = slice(None) if eligible_frames is None else eligible_frames[clip.key]
            rows_by_map[match["map"]].append((
                clip,
                frames[included][pos[begin:end][included]],
                frames[included][neg[begin:end][included]],
            ))

    retained = {}
    report = []
    for map_name, clips in sorted(rows_by_map.items()):
        original_pos = sum(len(pos) for _, pos, _ in clips)
        original_neg = sum(len(neg) for _, _, neg in clips)
        existing_pos, existing_neg = (existing_counts or {}).get(map_name, (0, 0))
        negative_count = (existing_pos + original_pos + 2) // 4 - existing_neg
        if not 0 < negative_count <= original_neg:
            raise ValueError(f"Insufficient positive or background frames for {map_name}")
        rng = np.random.default_rng(seed + int.from_bytes(sha256(map_name.encode()).digest()[:4], "little"))
        sample = np.sort(rng.choice(original_neg, negative_count, replace=False))
        offset = 0
        for clip, positives, negatives in clips:
            start, end = sample.searchsorted([offset, offset + len(negatives)])
            kept_negative = negatives[sample[start:end] - offset]
            selected = np.concatenate((positives, kept_negative))
            order = selected.argsort()
            flags = np.arange(len(selected)) < len(positives)
            if len(selected):
                retained[clip.key] = (selected[order], flags[order])
            offset += len(negatives)
        report.append({
            "map": map_name, "positive": original_pos, "negative": negative_count,
            "negative_available": original_neg,
            "ambiguous_or_unknown": sum(c.frame_count for c, _, _ in clips) - original_pos - original_neg,
        })

    plans = []
    for match in matches:
        clips = tuple(clips_by_match[match["match_id"]])
        tables = []
        for clip in clips:
            if clip.key in retained:
                indices, positive = retained[clip.key]
                tables.append(pa.table({
                    "sample_key": [clip.key] * len(indices),
                    "frame_idx": pa.array(indices, type=pa.int64()),
                    "positive": positive,
                }))
        if not tables:
            raise ValueError(f"No retained frames for {match['match_id']}")
        plans.append(MatchPlan(match, clips, pa.concat_tables(tables).combine_chunks()))
    return plans, report


def select_filter(indices):
    cuts = np.flatnonzero(np.diff(indices) != 1) + 1
    starts, ends = np.r_[0, cuts], np.r_[cuts - 1, len(indices) - 1]
    conditions = [
        f"eq(n,{indices[start]})" if start == end else f"between(n,{indices[start]},{indices[end]})"
        for start, end in zip(starts, ends)
    ]
    return "select='" + "+".join(conditions) + f"',setpts=N/({FPS}*TB)"


def video_info(path):
    output = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
        "stream=codec_name,width,height,nb_frames,r_frame_rate", "-of", "json", str(path),
    ])
    stream, = json.loads(output)["streams"]
    return stream


def verify_video(path, frames):
    stream = video_info(path)
    if (
        stream["codec_name"] != "hevc" or int(stream["nb_frames"]) != frames
        or (stream["width"], stream["height"]) != (SOURCE_WIDTH, SOURCE_HEIGHT)
        or stream["r_frame_rate"] != f"{FPS}/1"
    ):
        raise ValueError(f"Output video properties differ from the plan for {path}: {stream}")


def encode_video(clip, indices, directory, quality):
    source = clip.rgb
    target = directory / source.name
    if target.is_file():
        verify_video(target, len(indices))
        return
    source_info = video_info(source)
    if (
        int(source_info["nb_frames"]) != clip.frame_count
        or (source_info["width"], source_info["height"]) != (SOURCE_WIDTH, SOURCE_HEIGHT)
        or source_info["r_frame_rate"] != f"{FPS}/1"
    ):
        raise ValueError(f"Source video properties differ from the annotations for {clip.key}: {source_info}")
    temporary = target.with_suffix(".partial.mp4")
    subprocess.run([
        "ffmpeg", "-y", "-nostdin", "-v", "error", "-threads", "2", "-filter_threads", "1",
        "-i", str(source), "-vf", select_filter(indices), "-map", "0:v:0", "-an",
        "-fps_mode", "passthrough", "-c:v", "hevc_nvenc", "-preset", "p4", "-tune", "hq",
        "-rc", "vbr", "-b:v", "0", "-cq", str(quality), "-tag:v", "hvc1", str(temporary),
    ], check=True)
    verify_video(temporary, len(indices))
    temporary.replace(target)


def pose_index_mark(path):
    return (pq.ParquetFile(path).schema_arrow.metadata or {}).get(INDEX_MARK)


def filter_poses(source, target, plan, retained):
    fingerprint = plan.fingerprint.encode()
    if target.is_file():
        if pose_index_mark(target) != fingerprint:
            raise ValueError(f"Staged pose index mismatch in {target}")
        return
    masks = {}
    for clip in plan.clips:
        mask = np.zeros(clip.frame_count, dtype=bool)
        if clip.key in retained:
            mask[retained[clip.key]] = True
        masks[(clip.round_index, clip.pov_index)] = mask

    original = pq.ParquetFile(source)
    source_schema = original.schema_arrow
    columns = [original.schema.names.index(name) for name in ("round_idx", "pov_idx", "frame_idx")]
    metadata = dict(source_schema.metadata or {})
    metadata[INDEX_MARK] = fingerprint
    schema = source_schema.with_metadata(metadata)
    temporary = target.with_suffix(".partial.parquet")
    batches = []
    pending = expected = 0
    with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
        for group_number in range(original.num_row_groups):
            group = original.metadata.row_group(group_number)
            markers = [group.column(column).statistics for column in columns]
            mask = None
            if all(stat is not None and stat.has_min_max for stat in markers):
                round_stat, pov_stat, frame_stat = markers
                if round_stat.min == round_stat.max and pov_stat.min == pov_stat.max:
                    mask = masks.get((round_stat.min, pov_stat.min))
                    if mask is None:
                        raise ValueError(f"Pose rows belong to an unknown clip in {source}")
                    if not mask[frame_stat.min:frame_stat.max + 1].any():
                        continue
            batch = original.read_row_group(group_number, use_threads=False)
            frames = batch["frame_idx"].to_numpy()
            if mask is None:
                rounds, povs = (batch[name].to_numpy() for name in ("round_idx", "pov_idx"))
                keep = np.zeros(len(frames), dtype=bool)
                for r, p in set(zip(rounds, povs)):
                    positions = (rounds == r) & (povs == p)
                    keep[positions] = masks[(r, p)][frames[positions]]
            else:
                keep = mask[frames]
            if not keep.all():
                batch = batch.filter(pa.array(keep))
            if len(batch):
                batches.append(batch)
                pending += len(batch)
                expected += len(batch)
            if pending >= 8192:
                writer.write_table(pa.concat_tables(batches))
                batches.clear()
                pending = 0
        if batches:
            writer.write_table(pa.concat_tables(batches))
    filtered = pq.ParquetFile(temporary)
    if filtered.metadata.num_rows != expected or pose_index_mark(temporary) != fingerprint:
        raise ValueError(f"Staged pose file failed verification for {plan.match_id}")
    temporary.replace(target)


def paths(root, stage, plan):
    return (
        root / plan.info["rgb_dir"], root / plan.info["pose_path"],
        stage / plan.match_id / "rgb", stage / plan.match_id / "poses.parquet",
    )


def prepare(root, stage, plans, video_workers, pose_workers, quality):
    with ThreadPoolExecutor(video_workers) as videos, ThreadPoolExecutor(pose_workers) as poses:
        video_jobs, pose_jobs = {}, {}
        for plan in plans:
            live_rgb, live_poses, staged_rgb, staged_poses = paths(root, stage, plan)
            if (live_rgb / RETAINED_INDEX).exists():
                raise ValueError(f"Already curated {plan.match_id}; verify or commit the existing stage")
            staged_rgb.mkdir(parents=True, exist_ok=True)
            index_path = staged_rgb / RETAINED_INDEX
            staged_mark = {INDEX_MARK: plan.fingerprint.encode(), b"hevc_cq": str(quality).encode()}
            if index_path.is_file():
                existing = pq.read_table(index_path)
                if existing.schema.metadata != staged_mark or not existing.equals(plan.index):
                    raise ValueError(f"Existing stage uses a different plan for {plan.match_id}")
            else:
                temporary = index_path.with_suffix(".partial.parquet")
                pq.write_table(plan.index.replace_schema_metadata(staged_mark), temporary, compression="zstd")
                temporary.replace(index_path)
            retained = plan.by_clip()
            pose_jobs[poses.submit(filter_poses, live_poses, staged_poses, plan, retained)] = plan.match_id
            for clip in plan.clips:
                if clip.key in retained:
                    video_jobs[videos.submit(encode_video, clip, retained[clip.key], staged_rgb, quality)] = clip.key
        for count, future in enumerate(as_completed(video_jobs | pose_jobs), 1):
            future.result()
            if future in pose_jobs:
                print(json.dumps({"event": "poses_ready", "match": pose_jobs[future]}), flush=True)
            if count % 50 == 0:
                print(json.dumps({"event": "progress", "completed_jobs": count, "jobs": len(video_jobs) + len(pose_jobs)}), flush=True)


def index_mark(directory):
    path = directory / RETAINED_INDEX
    if not path.is_file():
        return None
    return (pq.ParquetFile(path).schema_arrow.metadata or {}).get(INDEX_MARK)


def exchange(left, right):
    """Exchange names atomically on Linux, preserving the old file at the staging path."""
    libc = ctypes.CDLL(None, use_errno=True)
    result = libc.renameat2(-100, bytes(left), -100, bytes(right), 2)
    if result:
        errno = ctypes.get_errno()
        raise OSError(errno, f"Could not exchange {left} and {right}")


def byte_size(path):
    if path.is_file():
        return path.stat().st_size
    return sum(file.stat().st_size for file in path.rglob("*") if file.is_file())


def check_prepared(root, stage, plans, cap):
    projected = byte_size(root.parent)
    videos = []
    for plan in plans:
        live_rgb, live_poses, staged_rgb, staged_poses = paths(root, stage, plan)
        fingerprint = plan.fingerprint.encode()
        rgb_mark, poses_mark = index_mark(live_rgb), pose_index_mark(live_poses)
        if rgb_mark not in (None, fingerprint) or poses_mark not in (None, fingerprint):
            raise ValueError(f"Live data belongs to a different plan for {plan.match_id}")
        rgb_curated = rgb_mark == fingerprint
        poses_curated = poses_mark == fingerprint
        rgb = live_rgb if rgb_curated else staged_rgb
        poses = live_poses if poses_curated else staged_poses
        if index_mark(rgb) != fingerprint or not poses.is_file() or pose_index_mark(poses) != fingerprint:
            raise ValueError(f"Prepared media missing or mismatched for {plan.match_id}")
        staged_files = {path.name for path in rgb.glob("*.rgb.mp4")}
        retained = plan.by_clip()
        if staged_files != {f"{key}.rgb.mp4" for key in retained}:
            raise ValueError(f"Prepared clips missing or unexpected for {plan.match_id}")
        videos.extend((rgb / f"{key}.rgb.mp4", len(frames)) for key, frames in retained.items())
        projected += byte_size(rgb) - byte_size(live_rgb) + byte_size(poses) - byte_size(live_poses)
    if projected > cap:
        raise ValueError(f"Result would exceed the data cap: {projected} > {cap}")
    with ThreadPoolExecutor(8) as executor:
        for future in as_completed([executor.submit(verify_video, path, count) for path, count in videos]):
            future.result()
    return projected


def commit(root, stage, plans, cap):
    projected = check_prepared(root, stage, plans, cap)
    print(json.dumps({"event": "stage_verified", "projected_bytes": projected}), flush=True)
    for plan in plans:
        live_rgb, live_poses, staged_rgb, staged_poses = paths(root, stage, plan)
        fingerprint = plan.fingerprint.encode()
        if index_mark(live_rgb) != fingerprint:
            exchange(live_rgb, staged_rgb)
        if pose_index_mark(live_poses) != fingerprint:
            exchange(live_poses, staged_poses)
        if index_mark(live_rgb) != fingerprint or pose_index_mark(live_poses) != fingerprint:
            raise RuntimeError(f"Live index verification failed for {plan.match_id}")
        if staged_rgb.exists():
            if index_mark(staged_rgb) is not None:
                raise RuntimeError(f"Expected raw backup in {staged_rgb}")
            shutil.rmtree(staged_rgb)
        if staged_poses.exists():
            if pose_index_mark(staged_poses) is not None:
                raise RuntimeError(f"Expected raw backup in {staged_poses}")
            staged_poses.unlink()
        print(json.dumps({"event": "match_committed", "match": plan.match_id}), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "prepare", "commit"))
    parser.add_argument("--root", type=Path, default=Path("data/counterstrike-1k"))
    parser.add_argument("--stage", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--video-workers", type=int, default=6)
    parser.add_argument("--pose-workers", type=int, default=3)
    parser.add_argument("--cq", type=int, default=23)
    parser.add_argument("--size-cap-gb", type=float, default=101)
    args = parser.parse_args()
    root, stage = args.root.resolve(), args.stage.resolve()
    if stage.is_relative_to(root.parent):
        parser.error("stage must be outside the capped data directory")
    if not 1 <= args.cq <= 51 or min(args.video_workers, args.pose_workers) < 1:
        parser.error("invalid HEVC quality or worker count")
    plans, report = build_plan(root, args.seed)
    print(json.dumps({"event": "plan", "maps": report, "frames": sum(len(plan.index) for plan in plans)}), flush=True)
    if args.action == "prepare":
        prepare(root, stage, plans, args.video_workers, args.pose_workers, args.cq)
        print(json.dumps({"event": "prepared", "stage_bytes": byte_size(stage)}), flush=True)
    elif args.action == "commit":
        before = byte_size(root.parent)
        commit(root, stage, plans, round(args.size_cap_gb * 1e9))
        report = {"seed": args.seed, "split": "train", "maps": report, "before_bytes": before}
        path = root / "metadata/curation_report.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        report["after_bytes"] = byte_size(root.parent)
        path.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({"event": "committed", **report}), flush=True)


if __name__ == "__main__":
    main()
