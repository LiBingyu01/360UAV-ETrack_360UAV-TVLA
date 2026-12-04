"""Bounded BF16 feature cache. Frozen features are data, never CPU offload."""
from collections import OrderedDict
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile

import numpy as np
import torch


def tensor_key(value, *, prefix=''):
    x = torch.as_tensor(value).detach().cpu().contiguous()
    h = hashlib.sha256(prefix.encode())
    h.update(str((tuple(x.shape), x.dtype)).encode())
    h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def frame_key(sample, index, *, prefix):
    """Original frame identity + preprocessing, with a pixel fallback at deploy."""
    identities = sample.get('image_frame_ids')
    if identities is None:
        return tensor_key(sample['images'][index], prefix=prefix)
    identity = (prefix, sample['episode_id'], int(identities[index]),
                sample['metadata']['observation'], tuple(sample['images'][index].shape))
    return hashlib.sha256(repr(identity).encode()).hexdigest()


def checkpoint_namespace(root, relative, name):
    """Invalidate caches when local frozen weights or their index change."""
    base = Path(root) / relative
    entries = []
    for p in sorted(base.rglob('*')):
        if p.is_file() and p.suffix in ('.pt', '.bin', '.safetensors', '.json', '.pth'):
            s = p.stat()
            entries.append((str(p.relative_to(base)), s.st_size, s.st_mtime_ns))
    return name + '-v1-' + hashlib.sha256(repr(entries).encode()).hexdigest()[:16]


class TensorFeatureCache:
    """Atomic single-file entries, mmap reads, bounded host LRU per process."""
    def __init__(self, root, *, enabled=True, max_memory_bytes=64 * 1024**2, disk=True):
        self.root = Path(root) if root else None
        self.disk = bool(disk)
        self.enabled = bool(enabled and (root or not self.disk))
        self.memory = OrderedDict()
        self.max_memory_bytes = max_memory_bytes
        self.memory_bytes = 0
        self.hits = self.misses = self.writes = self.bytes_written = 0
        if self.enabled and self.disk:
            self.root.mkdir(parents=True, exist_ok=True)

    def _path(self, key):
        return self.root / key[:2] / (key + '.features')

    def _remember(self, key, values):
        size = sum(x.numel() * x.element_size() for x in values.values())
        if size > self.max_memory_bytes:
            return
        if key in self.memory:
            old = self.memory.pop(key)
            self.memory_bytes -= sum(x.numel() * x.element_size() for x in old.values())
        while self.memory and self.memory_bytes + size > self.max_memory_bytes:
            _, old = self.memory.popitem(last=False)
            self.memory_bytes -= sum(x.numel() * x.element_size() for x in old.values())
        self.memory[key] = values
        self.memory_bytes += size

    def get(self, key):
        if not self.enabled:
            return None
        if key in self.memory:
            self.hits += 1
            self.memory.move_to_end(key)
            return {n: t.clone() for n, t in self.memory[key].items()}
        if not self.disk:
            self.misses += 1
            return None
        path = self._path(key)
        if not path.exists():
            self.misses += 1
            return None
        with path.open('rb') as f:
            size = struct.unpack('<I', f.read(4))[0]
            specs = json.loads(f.read(size))
        mapped = np.memmap(path, mode='r', dtype=np.uint8, offset=4 + size)
        values = {}
        for n, spec in specs.items():
            raw = np.array(mapped[spec['offset']:spec['offset'] + spec['bytes']], copy=True)
            values[n] = torch.from_numpy(raw).view(getattr(torch, spec['dtype'])).reshape(spec['shape'])
        del mapped
        self._remember(key, values)
        self.hits += 1
        return {n: t.clone() for n, t in values.items()}

    def put(self, key, values):
        if not self.enabled:
            return
        values = {n: t.detach().cpu().to(torch.bfloat16 if t.is_floating_point() else t.dtype).contiguous().clone()
                  for n, t in values.items()}
        if not self.disk:
            self._remember(key, values)
            return
        path = self._path(key)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            specs, offset = {}, 0
            for n, t in values.items():
                length = t.numel() * t.element_size()
                specs[n] = dict(dtype=str(t.dtype).removeprefix('torch.'), shape=list(t.shape),
                                offset=offset, bytes=length)
                offset += length
            header = json.dumps(specs).encode()
            fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=path.parent)
            try:
                with os.fdopen(fd, 'wb') as f:
                    f.write(struct.pack('<I', len(header)))
                    f.write(header)
                    for t in values.values():
                        f.write(t.reshape(-1).view(torch.uint8).numpy().tobytes())
                os.replace(temporary, path)
            finally:
                if os.path.exists(temporary):
                    os.unlink(temporary)
            self.writes += 1
            self.bytes_written += offset + len(header) + 4
        self._remember(key, values)

    def stats(self):
        total = self.hits + self.misses
        return dict(hits=self.hits, misses=self.misses, hit_rate=self.hits / total if total else 0.,
                    writes=self.writes, bytes_written=self.bytes_written, memory_bytes=self.memory_bytes,
                    disk_enabled=self.enabled and self.disk)


def freeze_all(module):
    module.requires_grad_(False)


def trainable_report(module):
    total = sum(p.numel() for p in module.parameters())
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    return dict(total_params=total, trainable_params=trainable, trainable_ratio=trainable / total)


def cached_encoder(module, method, cache, prefix):
    """Memoize a frozen tensor encoder; keys include tokenizer masks / scales."""
    if any(p.requires_grad for p in module.parameters()):
        raise ValueError('Feature caching requires a fully frozen encoder')
    original = getattr(module, method)
    def identity(value):
        if torch.is_tensor(value):return tensor_key(value)
        if isinstance(value,(list,tuple)):return repr([identity(v) for v in value])
        return repr(value)
    def run(*args, **kwargs):
        module.eval()
        parts = [prefix]
        for value in (*args, *[kwargs[k] for k in sorted(kwargs)]):
            parts.append(identity(value))
        key = hashlib.sha256('|'.join(parts).encode()).hexdigest()
        saved = cache.get(key)
        if saved is None:
            with torch.no_grad():
                result = original(*args, **kwargs)
            if not torch.is_tensor(result):
                raise TypeError('Expected a tensor from frozen encoder')
            result = result.to(torch.bfloat16) if result.is_floating_point() else result
            cache.put(key, {'output': result})
            return result
        return saved['output'].to(args[0].device)
    setattr(module, method, run)


def configure_wam_peft(model, name, cache_dir, last_layers=4, *, feature_cache_disk=True):
    """Keep native interfaces and final four action/video blocks trainable."""
    if last_layers < 1:
        raise ValueError('last_layers must be positive')
    freeze_all(model)
    video = model.video_expert if name == 'fastwam' else model.video_backbone.dit
    action = model.action_expert if name == 'fastwam' else model.action_backbone
    for expert in (video, action):
        for block in expert.blocks[-last_layers:]:
            block.requires_grad_(True)
    for key in ('action_encoder', 'head' if name == 'fastwam' else 'action_decoder'):
        getattr(action, key).requires_grad_(True)
    # A trainable proprio input would require backward through every frozen
    # video block. Keep the pretrained proprio encoder and embeddings fixed.
    vae = model.vae if name == 'fastwam' else model.video_backbone.vae
    text = model.text_encoder if name == 'fastwam' else model.video_backbone.text_encoder
    model.feature_cache = TensorFeatureCache(cache_dir, disk=feature_cache_disk)
    cached_encoder(vae.model, 'encode', model.feature_cache, name + '-vae-current-frame')
    cached_encoder(text, 'forward', model.feature_cache, name + '-t5-tokens')
    return model.feature_cache
