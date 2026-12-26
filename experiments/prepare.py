"""Verify the pinned training files and prepare only the requested public datasets."""
import argparse
from fedfe.datasets import vision
from fedfe.datasets import meddata as md
from urllib.request import urlopen
from fedfe.paths import CONFIGS
from fedfe.sources import prepare, TRAINING
import hashlib,json
from pathlib import Path

def checked_get(path,url,digest):
    if path.exists():
        raw=path.read_bytes()
    else:
        with urlopen(url,timeout=120) as f:
            raw=f.read(8_000_000)
    md.verify(hashlib.sha256(raw).hexdigest()==digest, f'SHA-256 mismatch for {path.name}')
    if not path.exists():
        path.parent.mkdir(exist_ok=True,parents=True)
        with path.open('xb') as stream:
            stream.write(raw)
    print('OK',path.name,flush=True)


def main():
    options=argparse.ArgumentParser(description=__doc__)
    names=list(vision.FILES)+list(md.SETS)
    options.add_argument('--datasets',nargs='+',choices=names,default=list(vision.FILES))
    options.add_argument('--all',action='store_true',help='Include the original three medical datasets')
    a=options.parse_args()
    prepare(TRAINING, download=True)
    sources=json.loads((CONFIGS/'sources.json').read_text())
    for dataset in (names if a.all else a.datasets):
        if dataset in vision.FILES:
            vision.ensure(dataset,download=True)
            print('Verified',dataset,flush=True)
            continue
        d=sources[dataset]
        url=d['retrieved_from'].replace('https://github.com/','https://raw.githubusercontent.com/').replace('/blob/','/')
        try:
            checked_get(md.DATA/d['file'],url,md.SETS[dataset][2])
        except (OSError, ValueError) as exc:
            if (md.DATA/d['file']).exists():raise
            print('Mirror unavailable, trying official archive',dataset,type(exc).__name__)
            md.ensure_file(dataset,True)
        md.ensure_file(dataset)

if __name__ == "__main__":
    main()
