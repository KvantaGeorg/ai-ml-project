"""Build a fresh, independent test set (never used for training or model selection).

Phishing: PhishTank verified-online dump + OpenPhish public feed (downloaded today).
Legitimate: Tranco top-1M list (popular registrable domains), sampled across ranks.
Every registrable domain that appears anywhere in PhiUSIIL (train/val/test) is removed,
so these are domains the models have never seen.

Output: data/processed/fresh.csv (url, domain, label, source) and reports/fresh_data_report.json
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import csv, datetime, hashlib, io, json, zipfile
import pandas as pd
import requests
from src.preprocessing import parse_url

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data/raw/fresh'
SOURCES = {
    'phishtank': 'http://data.phishtank.com/data/online-valid.csv',
    'openphish': 'https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt',
    'tranco': 'https://tranco-list.eu/top-1m.csv.zip',
}
HEADERS = {'User-Agent': 'student-ml-course-project/1.0'}
SEED = 42


def download(name, url):
    path = RAW / (name + ('.zip' if url.endswith('.zip') else '.csv' if url.endswith('.csv') else '.txt'))
    if not path.exists():
        r = requests.get(url, headers=HEADERS, timeout=180)
        r.raise_for_status()
        path.write_bytes(r.content)
    return path


def parsed(url):
    try:
        p = parse_url(str(url))
        return None if p['too_long'] else p
    except (ValueError, UnicodeError):
        return None


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    files = {k: download(k, u) for k, u in SOURCES.items()}
    seen = set()
    for split in ('train', 'val', 'test'):
        seen |= set(pd.read_csv(ROOT / f'data/processed/{split}.csv', usecols=['domain']).domain)

    phish = []
    with open(files['phishtank'], encoding='utf-8', errors='replace') as f:
        phish += [('phishtank', row['url']) for row in csv.DictReader(f)]
    phish += [('openphish', line.strip()) for line in files['openphish'].read_text().splitlines() if line.strip()]
    rows, dropped = [], {'invalid': 0, 'seen_domain': 0}
    for source, url in phish:
        p = parsed(url)
        if not p: dropped['invalid'] += 1; continue
        if p['domain'] in seen: dropped['seen_domain'] += 1; continue
        rows.append((p['url'], p['host'], p['domain'], 1, source))
    ph = pd.DataFrame(rows, columns=['url', 'host', 'domain', 'label', 'source'])
    # One URL per hostname, and at most 3 hostnames per registrable domain, so one campaign cannot dominate.
    ph = ph.drop_duplicates('host').groupby('domain', group_keys=False).head(3)

    with zipfile.ZipFile(files['tranco']) as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'domain'])
    tr = tr[~tr.domain.isin(seen)]
    # Popular sites are easy. Sample across ranks 1..1M (stratified by rank band) rather than the top only.
    bands = pd.cut(tr['rank'], [0, 10_000, 100_000, 1_000_000], labels=['top10k', '10k-100k', '100k-1M'])
    n_legit = len(ph)
    legit = tr.groupby(bands, observed=True, group_keys=False).apply(
        lambda g: g.sample(min(len(g), n_legit // 3 + 1), random_state=SEED))
    lrows = []
    for rank, dom, band in zip(legit['rank'], legit.domain, bands[legit.index]):
        p = parsed('https://' + dom)
        if p and p['domain'] not in seen:
            lrows.append((p['url'], p['host'], p['domain'], 0, f'tranco:{band}'))
    lg = pd.DataFrame(lrows, columns=ph.columns).head(n_legit)

    fresh = pd.concat([ph, lg]).sample(frac=1, random_state=SEED).reset_index(drop=True)
    (ROOT / 'data/processed').mkdir(parents=True, exist_ok=True)
    fresh.to_csv(ROOT / 'data/processed/fresh.csv', index=False)
    report = {
        'built_on': datetime.date.today().isoformat(),
        'sources': SOURCES,
        'sha256': {k: hashlib.sha256(v.read_bytes()).hexdigest() for k, v in files.items()},
        'phishing_raw_urls': len(phish), 'dropped': dropped,
        'phishing_rows': len(ph), 'phishing_by_source': ph.source.value_counts().to_dict(),
        'legitimate_rows': len(lg), 'legitimate_by_band': lg.source.value_counts().to_dict(),
        'domain_overlap_with_phiusiil': 0,
        'phishing_with_subdomain_fraction': float((ph.host != ph.domain).mean()),
        'legitimate_with_subdomain_fraction': float((lg.host != lg.domain).mean()),
        'caveats': [
            'Never used for training, threshold choice or model selection.',
            'Legitimate examples are bare registrable domains from Tranco; phishing hosts are often subdomains. '
            'A subdomain shortcut can inflate or deflate scores; see the subdomain fractions above.',
            'Feeds contain currently live phishing; labels reflect the download date.',
        ],
    }
    (ROOT / 'reports/fresh_data_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
