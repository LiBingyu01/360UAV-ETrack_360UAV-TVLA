#!/usr/bin/env python3
"""Verify and restore 360UAV-ETrack without concatenating large archive shards."""
import argparse
import bisect
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import zipfile

class ShardReader(io.RawIOBase):
    """Seekable view of ordered shards; only one shard descriptor stays open."""
    def __init__(self, paths):
        super().__init__()
        self.paths = [Path(p) for p in paths]
        self.ends = []
        for p in self.paths:
            self.ends.append((self.ends[-1] if self.ends else 0) + p.stat().st_size)
        self.length = self.ends[-1]
        self.pos = 0
        self.handle = None
        self.index = -1
    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.pos
    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR: offset += self.pos
        elif whence == os.SEEK_END: offset += self.length
        elif whence != os.SEEK_SET: raise ValueError('Invalid seek mode')
        if offset < 0: raise ValueError('Negative seek')
        self.pos = offset
        return self.pos
    def read(self, size=-1):
        if size is None or size < 0: size = max(0, self.length-self.pos)
        size = min(size, max(0, self.length-self.pos))
        pieces = []
        while size:
            i = bisect.bisect_right(self.ends, self.pos)
            start = self.ends[i-1] if i else 0
            if self.index != i:
                if self.handle is not None: self.handle.close()
                self.handle = self.paths[i].open('rb')
                self.index = i
            self.handle.seek(self.pos-start)
            chunk = self.handle.read(min(size, self.ends[i]-self.pos))
            if not chunk: raise IOError('Unexpected end of shard: '+str(self.paths[i]))
            pieces.append(chunk)
            self.pos += len(chunk)
            size -= len(chunk)
        return b''.join(pieces)
    def readinto(self, buffer):
        data = self.read(len(buffer))
        buffer[:len(data)] = data
        return len(data)
    def close(self):
        if self.handle is not None: self.handle.close()
        super().close()

def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(16*1024*1024), b''): h.update(chunk)
    return h.hexdigest()

def checked_path(destination, name):
    p = PurePosixPath(name)
    if p.is_absolute() or '..' in p.parts: raise ValueError('Unsafe archive path: '+name)
    target = destination.joinpath(*p.parts)
    if not target.resolve().is_relative_to(destination.resolve()):
        raise ValueError('Path escapes destination: '+name)
    return target

def extract_zip(paths, destination, category):
    with ShardReader(paths) as stream, zipfile.ZipFile(stream) as archive:
        for member in archive.infolist():
            if not member.filename.startswith(category+'/'):
                raise ValueError('Unexpected category: '+member.filename)
            target = checked_path(destination, member.filename)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open('wb') as dst:
                shutil.copyfileobj(src, dst, 1024*1024)

def extract_tar(stream, destination, experiment=False):
    with tarfile.open(fileobj=stream, mode='r|*') as archive:
        for member in archive:
            checked_path(destination, member.name)
            if member.issym() and experiment:
                parts = PurePosixPath(member.name).parts
                if len(parts) != 4 or parts[0] != 'experiment_xyz_yaw' or parts[-1] != 'frames':
                    raise ValueError('Unexpected experiment symlink: '+member.name)
                # Source archives record absolute paths on the publisher's machine.
                # Store portable links to the corresponding primary ERP directory.
                member.linkname = os.path.relpath(
                    destination/parts[1]/parts[2]/'frames',
                    destination/parts[0]/parts[1]/parts[2])
            archive.extract(member, path=destination, filter='data')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--download-dir', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--group', choices=('primary','experiment','all'), default='all')
    parser.add_argument('--verify-only', action='store_true')
    parser.add_argument('--skip-checksum', action='store_true', help='Only if these files were already verified')
    parser.add_argument('--overwrite', action='store_true', help='Allow restoring into existing category directories')
    args = parser.parse_args()
    download = args.download_dir.resolve()
    output = args.output_dir.resolve()
    manifest = json.loads((download/'release_manifest.json').read_text())
    include_primary = args.group in ('primary','all')
    include_experiment = args.group in ('experiment','all')
    items = []
    if include_primary:
        items += [p for s in manifest['primary']['sources'] for p in s['parts']]
        items += manifest['support_archives']
    if include_experiment: items += manifest['experiment']['parts']
    for item in items:
        p = download/item['path']
        if p.stat().st_size != item['size']: raise ValueError('Size mismatch: '+str(p))
        if not args.skip_checksum and sha256(p) != item['sha256']:
            raise ValueError('SHA256 mismatch: '+str(p))
        print('Verified',item['path'],flush=True)
    if args.verify_only: return
    primary_dirs = [output/'train_data'/s['name'] for s in manifest['primary']['sources']]
    affected = (primary_dirs if include_primary else []) + ([output/'train_data/experiment_xyz_yaw'] if include_experiment else [])
    if not args.overwrite:
        for p in affected:
            if p.exists() and any(p.iterdir()):
                raise FileExistsError(str(p)+' is nonempty; choose an empty output directory or use --overwrite')
    output.mkdir(parents=True, exist_ok=True)
    (output/'train_data').mkdir(exist_ok=True)
    if include_primary:
        for source in manifest['primary']['sources']:
            print('Restoring',source['name'],flush=True)
            extract_zip([download/p['path'] for p in source['parts']], output/'train_data', source['name'])
        for item in manifest['support_archives']:
            with (download/item['path']).open('rb') as stream: extract_tar(stream,output)
        link = output/'split'
        if not link.exists() and not link.is_symlink(): link.symlink_to('train_data/split',target_is_directory=True)
    if include_experiment:
        print('Restoring experiment_xyz_yaw',flush=True)
        with ShardReader([download/p['path'] for p in manifest['experiment']['parts']]) as stream:
            extract_tar(stream,output/'train_data',experiment=True)
        if not include_primary:
            missing = [p for p in primary_dirs if not p.is_dir()]
            if missing: print('Experiment B requires the primary ERP directories; restore --group primary before using B.',flush=True)
    print('Restored to',output,flush=True)

if __name__ == '__main__': main()
