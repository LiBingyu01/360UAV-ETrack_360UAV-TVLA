# PanoUAV-E adaptation
"""Opt-in wall-clock profiling without changing model, sampling, or optimizer."""
import json
import time
from contextlib import contextmanager
from pathlib import Path


class TimedDataset:
    def __init__(self, dataset):
        self.dataset = dataset
        self.reset()

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        started = time.monotonic()
        sample = self.dataset[index]
        self.load_seconds += time.monotonic() - started
        self.samples += 1
        frames = len(sample['images'])
        self.history_frames += frames
        self.max_history_frames = max(self.max_history_frames, frames)
        return sample

    def reset(self):
        self.load_seconds = 0.
        self.samples = self.history_frames = self.max_history_frames = 0

    def consume(self):
        result = dict(data_seconds_local=self.load_seconds, samples_loaded_local=self.samples,
                      history_frames_local=self.history_frames,
                      max_history_frames_local=self.max_history_frames)
        self.reset()
        return result


class WallClockProfile:
    def __init__(self, output, *, enabled, synchronize=lambda: None, rank=0):
        self.enabled, self.synchronize, self.rank = enabled, synchronize, rank
        self.path = Path(output) / ('timing.jsonl' if rank == 0 else f'timing_rank{rank}.jsonl')
        self.boundary = None

    def write(self, **record):
        if self.enabled:
            with self.path.open('a') as f:
                f.write(json.dumps(record) + '\n')

    def start_training(self):
        if self.enabled:
            self.synchronize()
            self.boundary = time.monotonic()

    def update(self, step, **record):
        if self.enabled:
            self.synchronize()
            now = time.monotonic()
            self.write(phase='optimizer_update', step=step,
                       seconds=now-self.boundary, **record)
            self.boundary = time.monotonic()

    @contextmanager
    def phase(self, name, **record):
        if not self.enabled:
            yield
            return
        self.synchronize()
        started = time.monotonic()
        try:
            yield
        finally:
            self.synchronize()
            self.write(phase=name, seconds=time.monotonic()-started, **record)
            self.boundary = time.monotonic()
