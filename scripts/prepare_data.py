from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hashlib, io, json, zipfile
import pandas as pd
import requests
from sklearn.model_selection import GroupShuffleSplit
from src.preprocessing import parse_url

ROOT = Path(__file__).resolve().parents[1]
URL = 'https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip'

def main():
    for folder in ['data/raw','data/processed','model','reports','demo']:
        (ROOT/folder).mkdir(parents=True,exist_ok=True)
    raw = ROOT / 'data/raw/source.zip'
    if not raw.exists():
        r = requests.get(URL, timeout=120)
        r.raise_for_status()
        raw.write_bytes(r.content)
    with zipfile.ZipFile(raw) as z:
        name = next(n for n in z.namelist() if n.lower().endswith('.csv'))
        original = pd.read_csv(z.open(name), usecols=['URL', 'label'])
    rows = []
    rejected = long = 0
    for url, label in original.itertuples(index=False, name=None):
        try:
            p = parse_url(str(url))
            if p['too_long']:
                long += 1
                continue
            rows.append((p['url'], p['domain'], 1 - int(label)))
        except (ValueError, UnicodeError):
            rejected += 1
    df = pd.DataFrame(rows, columns=['url', 'domain', 'label'])
    conflicts = df.groupby('url').label.nunique()
    df = df[~df.url.isin(conflicts[conflicts > 1].index)].drop_duplicates('url').reset_index(drop=True)
    train, rest = next(GroupShuffleSplit(n_splits=1, test_size=.3, random_state=42).split(df, groups=df.domain))
    hold = df.iloc[rest]
    val, test = next(GroupShuffleSplit(n_splits=1, test_size=.5, random_state=42).split(hold, groups=hold.domain))
    splits = {'train': df.iloc[train], 'val': hold.iloc[val], 'test': hold.iloc[test]}
    sets = [set(d.domain) for d in splits.values()]
    assert not (sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2])
    for key, part in splits.items():
        part.to_csv(ROOT / f'data/processed/{key}.csv', index=False)
    report = {'source': URL, 'license': 'CC BY 4.0', 'source_sha256': hashlib.sha256(raw.read_bytes()).hexdigest(),
              'original_rows': len(original), 'invalid_rows': rejected, 'over_256_bytes': long,
              'conflicting_urls': int((conflicts > 1).sum()), 'unique_accepted_urls': len(df),
              'label_mapping': '1=phishing, 0=legitimate (inverted from UCI)', 'seed': 42,
              'split': 'GroupShuffleSplit by registrable domain including private suffixes',
              'domain_overlap': 0, 'splits': {k: {'rows': len(v), 'domains': v.domain.nunique(),
              'phishing_fraction': float(v.label.mean())} for k,v in splits.items()}}
    (ROOT / 'reports/data_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2), flush=True)
if __name__ == '__main__': main()
