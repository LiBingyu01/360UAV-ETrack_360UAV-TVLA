# PanoUAV-E adaptation
"""PanoUAV-E adaptation: read extracted episodes and unextracted ZIP episodes."""
from functools import lru_cache
from pathlib import Path
import io
import os
import zipfile


@lru_cache(maxsize=2)
def _zip(archive, pid):
    # Process ID prevents forked dataloader workers from sharing an open file offset.
    return zipfile.ZipFile(archive)


class EpisodeStore:
    def __init__(self, root, record):
        self.root, self.record = Path(root), record

    def read(self, name):
        if self.record.get("archive"):
            archive = str(self.root/self.record["archive"])
            return _zip(archive, os.getpid()).read(self.record["member_prefix"]+"/"+name)
        return (self.root/self.record["path"]/name).read_bytes()

    def prepare(self):
        # lru_cache permits concurrent misses. Open once before parallel frame
        # decoding so threads share one ZIP index and its synchronized reader.
        if self.record.get('archive'):
            _zip(str(self.root/self.record['archive']), os.getpid())

    def exists(self, name):
        if self.record.get("archive"):
            try:
                _zip(str(self.root/self.record["archive"]), os.getpid()).getinfo(self.record["member_prefix"]+"/"+name)
                return True
            except KeyError:
                return False
        return (self.root/self.record["path"]/name).is_file()

    def text(self, name):
        return self.read(name).decode("utf-8-sig")

    def image(self, name):
        from PIL import Image
        with Image.open(io.BytesIO(self.read(name))) as im:
            return im.convert("RGB")
