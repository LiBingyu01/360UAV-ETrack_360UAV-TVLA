"""Bounded, ordered CPU prefetch for exactly one training permutation."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor

from .epoch_sampling import epoch_update_indices, masked_padding_sample


class EpochPrefetch:
    """Prefetch real samples without advancing the trainer's committed cursor.

    Each returned batch includes its own end cursor. Speculative reads never
    change checkpoint progress. The final repeated slots have both losses masked.
    """
    def __init__(self, dataset, order, position, global_batch, *, workers=8, depth=2, stop_position=None):
        if workers < 1 or depth < 1:
            raise ValueError('Prefetch workers and depth must be positive')
        self.dataset, self.order = dataset, order
        self.position, self.global_batch, self.depth = position, global_batch, depth
        self.stop_position = len(order) if stop_position is None else min(stop_position, len(order))
        self.pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix='panouav-sample')
        self.pending = deque()
        self._fill()

    def _fill(self):
        while len(self.pending) < self.depth and self.position < self.stop_position:
            indices, real, end = epoch_update_indices(self.order, self.position, self.global_batch)
            futures = [self.pool.submit(self.dataset.__getitem__, int(i)) for i in indices[real]]
            self.pending.append((futures, real, end))
            self.position = end

    def __next__(self):
        if not self.pending:
            raise StopIteration
        futures, real, end = self.pending.popleft()
        samples = [future.result() for future in futures]
        if len(samples) < self.global_batch:
            samples.extend([masked_padding_sample(samples[-1])] * (self.global_batch-len(samples)))
        self._fill()
        return samples, real, end

    def close(self):
        for futures, _, _ in self.pending:
            for future in futures:
                future.cancel()
        self.pool.shutdown(wait=True, cancel_futures=True)
        self.pending.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
