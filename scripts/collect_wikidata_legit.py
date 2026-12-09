"""A legitimate test set that does NOT come from Tranco: official websites from Wikidata (property P856).

Why: our fresh legitimate sites were sampled from Tranco, and stage 2 reads popularity from Tranco, so false alarms
on them are optimistic. Wikidata lists the official site of universities, museums, companies, towns, newspapers...
chosen by editors, not by traffic: most of them are not in our popularity table.
Output: data/processed/wikidata_legit_test.csv (url, label=0, domain, kind), one row per registrable domain, without
any domain that is in training, calibration or the other test sets. Test only: never used for fitting or choices.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, time, urllib.parse, urllib.request
import pandas as pd
from src.preprocessing import extract

ROOT = Path(__file__).resolve().parents[1]; P = ROOT / 'data/processed'
KINDS = {'university': 'Q3918', 'museum': 'Q33506', 'newspaper': 'Q11032', 'hospital': 'Q16917', 'business': 'Q4830453', 'nonprofit': 'Q163740',
         'library': 'Q7075', 'school': 'Q3914', 'bank': 'Q22687', 'city': 'Q515', 'hotel': 'Q27686', 'theatre': 'Q24354', 'football club': 'Q476028',
         'publisher': 'Q2085381', 'software': 'Q7397', 'radio station': 'Q14350', 'restaurant': 'Q11707', 'political party': 'Q7278'}
host_of = lambda u: str(u).split('://', 1)[-1].split('/', 1)[0].split(':', 1)[0].split('@')[-1].lower().rstrip('.').removeprefix('www.')


def query(q):
    url = 'https://query.wikidata.org/sparql?format=json&query=' + urllib.parse.quote(q)
    for wait in (0, 10, 30):
        time.sleep(wait)
        try:
            return json.load(urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'student-ml-project/1.0'}), timeout=90))['results']['bindings']
        except Exception as e: err = e
    print('  failed:', err); return []


def main():
    rows = []
    for kind, q in KINDS.items():
        r = query(f'SELECT ?w WHERE {{ ?i wdt:P31 wd:{q}; wdt:P856 ?w }} LIMIT 4000')
        rows += [(x['w']['value'], kind) for x in r]; print(kind, len(r), flush=True); time.sleep(2)
    d = pd.DataFrame(rows, columns=['url', 'kind']); d['host'] = d.url.map(host_of)
    d = d[d.host.str.fullmatch(r'[a-z0-9.-]+\.[a-z]{2,}')]
    d['domain'] = d.host.map(lambda h: extract(h).top_domain_under_public_suffix or h)
    d = d[d.host == d.domain]  # the organisation's own domain, not a page on a platform (facebook.com/..., sites.google.com/...)
    parts = pd.read_csv(P / 'v5_fresh_parts.csv')
    seen = set(parts.domain) | set(pd.read_csv(P / 'v6_legit_subdomains.csv').domain)
    for f in ['train.csv', 'val.csv', 'test.csv']: seen |= set(pd.read_csv(P / f).domain)
    n0 = d.domain.nunique(); d = d[~d.domain.isin(seen)].drop_duplicates('domain').sample(frac=1, random_state=9)
    d = d.groupby('kind').head(700)  # no kind dominates
    d.assign(url='https://' + d.host, label=0)[['url', 'label', 'domain', 'kind']].to_csv(P / 'wikidata_legit_test.csv', index=False)
    print('domains', n0, '-> after removing ones seen in our data and balancing:', len(d)); print(d.kind.value_counts().to_string())


if __name__ == '__main__':
    main()
