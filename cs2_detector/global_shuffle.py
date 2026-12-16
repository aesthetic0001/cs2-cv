"""Globally permute lightweight frame references, then decode by clip in bounded windows."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from queue import Empty, Queue
from tempfile import TemporaryFile
from threading import Event

import cv2
import numpy as np
import torch

from .data import ReplayFrames


def shuffled_frames(clips, seed):
    """Return (clip index, packed video position) pairs for one exact-coverage epoch."""
    lengths = [clip.video_frame_count for clip in clips]
    frames = np.empty((sum(lengths), 2), dtype=np.int32)
    start = 0
    for index, length in enumerate(lengths):
        stop = start + length
        frames[start:stop, 0] = index
        frames[start:stop, 1] = np.arange(length)
        start = stop
    np.random.default_rng(seed).shuffle(frames)
    return frames


def decode_window(dataset, epoch_seed, refs, pool, store):
    """Parallelize sequential reads while saving every result at its scheduled index."""
    groups = defaultdict(list)
    for slot, (clip_id, position) in enumerate(refs.tolist()):
        groups[clip_id].append((position, slot))

    def decode(clip_id):
        clip = dataset.clips[clip_id]
        items = sorted(groups[clip_id])
        positions = [position for position, _ in items]
        samples = dataset.read_clip(clip, epoch_seed, positions=positions)
        try:
            for (_, slot), sample in zip(items, samples, strict=True):
                store(slot, sample)
        finally:
            samples.close()

    # Start the longest clips first to reduce idle workers near the window boundary.
    longest_first = sorted(groups, key=lambda i: dataset.clips[i].video_frame_count, reverse=True)
    for _ in pool.map(decode, longest_first):
        pass


class GlobalBatchLoader:
    """Read every curated frame once per epoch, including the final partial batch.

    Scratch storage is optional. An anonymous file lets the next window reuse
    slots as soon as images have been copied to their outgoing batch.
    """
    def __init__(self, dataset, batch_size, workers, window_batches, scratch=None, pin_memory=False,
                 max_batches=0):
        if not isinstance(dataset, ReplayFrames) or dataset.frame_stride != 1 or dataset.erase_probability:
            raise ValueError("Global shuffle requires ReplayFrames with stride 1 and masking disabled")
        if not all(c.retained_frames is not None for c in dataset.clips):
            raise ValueError("Global shuffle requires curated training clips")
        if min(batch_size, window_batches) < 1:
            raise ValueError("Batch and window sizes must be positive")
        self.dataset = dataset
        self.batch_size = batch_size
        self.workers = max(1, workers)
        self.capacity = batch_size * window_batches
        self.scratch = scratch
        self.pin_memory = pin_memory
        self.max_batches = max_batches

    def __iter__(self):
        seed = self.dataset.seed + self.dataset.epoch
        self.dataset.epoch += 1
        refs = shuffled_frames(self.dataset.clips, seed)
        if self.max_batches:
            refs = refs[:self.max_batches * self.batch_size]
        for images, targets, keys, _ in self.batches(refs, seed):
            yield images, targets, torch.zeros(len(keys), dtype=torch.bool), keys

    def batches(self, refs, seed):
        cv2.setNumThreads(1)
        size = min(len(refs), self.capacity)
        if not size:
            return
        shape = (self.dataset.padded_height, self.dataset.width, 3)
        nbytes = int(np.prod(shape))
        stop = Event()
        with ExitStack() as stack:
            if self.scratch is not None:
                os.makedirs(self.scratch, exist_ok=True)
                cache = stack.enter_context(TemporaryFile(dir=self.scratch))
                fd = cache.fileno()
                os.posix_fallocate(fd, 0, nbytes * size)
                free = Queue()
                for slot in range(size):
                    free.put(slot)
            pool = stack.enter_context(ThreadPoolExecutor(self.workers))
            producer = stack.enter_context(ThreadPoolExecutor(1))

            def prepare(window):
                records = [None] * len(window)

                def store(index, sample):
                    image, targets, _, key = sample
                    if self.scratch is None:
                        records[index] = image, targets, key
                        return
                    while not stop.is_set():
                        try:
                            slot = free.get(timeout=0.25)
                        except Empty:
                            continue
                        if os.pwrite(fd, image.numpy(), slot * nbytes) != nbytes:
                            raise OSError("Short frame cache write")
                        records[index] = slot, targets, key
                        return
                    raise InterruptedError("Global shuffle closed")

                decode_window(self.dataset, seed, window, pool, store)
                return records

            def read_batch(records, start):
                parts = records[start:start+self.batch_size]
                images = torch.empty((len(parts), *shape), dtype=torch.uint8, pin_memory=self.pin_memory)
                targets = torch.empty((len(parts), *parts[0][1].shape), dtype=parts[0][1].dtype,
                                      pin_memory=self.pin_memory)
                keys = []
                for i, (source, target, key) in enumerate(parts):
                    if self.scratch is None:
                        images[i].numpy()[:] = source.numpy()
                    else:
                        if os.preadv(fd, [images[i].numpy()], source * nbytes) != nbytes:
                            raise OSError("Short frame cache read")
                        free.put(source)
                    targets[i].copy_(target)
                    keys.append(key)
                    records[start+i] = None
                return images, targets, keys

            reader = stack.enter_context(ThreadPoolExecutor(1))
            try:
                pending = producer.submit(prepare, refs[:size])
                for base in range(0, len(refs), size):
                    records = pending.result()
                    following = refs[base+size:base+2*size]
                    if self.scratch is not None and len(following):
                        pending = producer.submit(prepare, following)
                    batch = reader.submit(read_batch, records, 0)
                    for start in range(0, len(records), self.batch_size):
                        images, targets, keys = batch.result()
                        end = start + len(keys)
                        if end < len(records):
                            batch = reader.submit(read_batch, records, end)
                        yield images, targets, keys, refs[base+start:base+end]
                    if self.scratch is None and len(following):
                        pending = producer.submit(prepare, following)
            finally:
                stop.set()
