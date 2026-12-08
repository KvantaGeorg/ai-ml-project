"""Save a timestamped snapshot of the phishing feeds (PhishTank online-valid + OpenPhish public feed).

Two snapshots taken hours apart give a real TIME test: links that appear only in the later snapshot were
published after every training decision, so no model can have seen them.
Usage: python scripts/snapshot_feeds.py --tag am   (morning)   ...   --tag pm   (evening)
Writes data/raw/snapshots/<UTC date>_<tag>/{phishtank.csv, openphish.txt, meta.json}. Never overwrites.
"""
from pathlib import Path
import argparse, datetime, hashlib, json
import requests

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {'phishtank.csv': 'http://data.phishtank.com/data/online-valid.csv',
           'openphish.txt': 'https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt'}
HEADERS = {'User-Agent': 'student-ml-course-project/1.0'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--tag', required=True); a = ap.parse_args()
    now = datetime.datetime.now(datetime.timezone.utc)
    out = ROOT / 'data/raw/snapshots' / f'{now:%Y-%m-%d}_{a.tag}'
    if out.exists(): raise SystemExit(f'{out} already exists, refusing to overwrite')
    out.mkdir(parents=True)
    meta = {'taken_at_utc': now.isoformat(timespec='seconds'), 'files': {}}
    for name, url in SOURCES.items():
        r = requests.get(url, headers=HEADERS, timeout=180); r.raise_for_status()
        (out / name).write_bytes(r.content)
        lines = r.content.count(b'\n')
        meta['files'][name] = {'url': url, 'bytes': len(r.content), 'lines': lines, 'sha256': hashlib.sha256(r.content).hexdigest()}
        print(name, len(r.content), 'bytes', lines, 'lines', flush=True)
    (out / 'meta.json').write_text(json.dumps(meta, indent=2))
    print('saved', out)


if __name__ == '__main__':
    main()
