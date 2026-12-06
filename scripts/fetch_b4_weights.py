"""Fetch the official DeepfakeBench B4 release and verify its SHA-256."""
import hashlib
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

URL = 'https://github.com/SCLBD/DeepfakeBench/releases/download/v1.0.1/effnb4_best.pth'
SHA = '74cbd82d7be1bf5e6adec717824274a95b4509b02e1e78401608d32b3cbeaf0f'
OUT = Path(__file__).resolve().parents[1] / 'models/deepfakebench_b4/effnb4_best.pth'


def feed(source, sink=None):
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(1024 * 1024), b''):
        digest.update(chunk)
        if sink is not None:
            sink.write(chunk)
    if digest.hexdigest() != SHA:
        raise ValueError('B4 SHA-256 mismatch. No files were replaced.')


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        with OUT.open('rb') as f:
            feed(f)
    else:
        temp = None
        try:
            with urlopen(URL, timeout=60) as source, NamedTemporaryFile(dir=OUT.parent, suffix='.part', delete=False) as sink:
                temp = Path(sink.name)
                feed(source, sink)
            temp.replace(OUT)
        finally:
            if temp and temp.exists():
                temp.unlink()
    print('Verified:', OUT)


if __name__ == '__main__':
    main()
