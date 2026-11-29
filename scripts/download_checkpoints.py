"""Restore published checkpoints, verifying the original SHA-256 checksums."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parents[1]


def sha256(path):
    checksum = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def download(asset, root=ROOT):
    root = Path(root).resolve()
    path = (root / asset['path']).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Asset destination must stay inside the repository')
    if path.is_file() and path.stat().st_size == asset['size'] and sha256(path) == asset['sha256']:
        print(f'Already verified: {asset["path"]}')
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.part')
    print(f'Downloading {asset["name"]}: {asset["size"] / 1e6:.1f} MB', flush=True)
    request = Request(asset['url'], headers={'User-Agent': 'Human-Pose-Estimation-v4'})
    checksum = hashlib.sha256()
    size = 0
    with urlopen(request, timeout=60) as response, temporary.open('wb') as stream:
        while block := response.read(8 * 1024 * 1024):
            stream.write(block)
            checksum.update(block)
            size += len(block)
    if size != asset['size'] or checksum.hexdigest() != asset['sha256']:
        raise ValueError(f'Size or SHA-256 mismatch: {asset["path"]}; original destination preserved')
    os.replace(temporary, path)
    print(f'Verified: {asset["path"]}', flush=True)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=['trained', 'resume', 'backbone', 'all'], default='trained')
    parser.add_argument('--model', choices=['simplebaseline_resnet50', 'vitpose_b', 'tokenpose_b'])
    args = parser.parse_args()
    assets = json.loads((ROOT / 'checkpoints/assets.json').read_text(encoding='utf-8'))
    for asset in assets:
        if (args.group == 'all' or asset['group'] == args.group) and (args.model is None or asset['name'] == args.model):
            download(asset)


if __name__ == '__main__':
    main()
