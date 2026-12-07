"""Collect domain registration dates (RDAP, IANA bootstrap) for a sample of fresh-set domains.

Used to train the "learned deep check": does domain age add information on top of the hostname models?
Only RDAP is used. Feeds would leak the label (they are where the phishing labels come from), and live site/TLS
checks are biased because many phishing sites are already offline.
Sample: up to N domains from fresh_stack (to fit) and N from the holdout (to evaluate), balanced by label.
Cache: data/raw/rdap_cache.json (re-runs only fetch what is missing).
"""
from pathlib import Path
import argparse, json, threading, time
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/raw/rdap_cache.json'
UA = {'User-Agent': 'SCN-course-project/1.0 (academic)', 'Accept': 'application/rdap+json'}
lock = threading.Lock()


def bootstrap():
    j = requests.get('https://data.iana.org/rdap/dns.json', timeout=20).json()
    return {t: urls[0].rstrip('/') for tlds, urls in j['services'] for t in tlds}


def fetch(domain, servers):
    tld = domain.rsplit('.', 1)[-1]
    base = servers.get(tld)
    if not base: return {'status': 'no_rdap'}
    for attempt in range(3):
        try:
            r = requests.get(f'{base}/domain/{domain}', headers=UA, timeout=10)
            if r.status_code == 429: time.sleep(3 + attempt * 4); continue
            if r.status_code == 404: return {'status': 'not_found'}
            if r.status_code != 200: return {'status': f'http_{r.status_code}'}
            ev = {e.get('eventAction'): e.get('eventDate') for e in r.json().get('events', [])}
            return {'status': 'ok', 'registered': ev.get('registration'), 'expires': ev.get('expiration')}
        except Exception as e:
            err = type(e).__name__
    return {'status': 'error'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--n', type=int, default=1200); ap.add_argument('--workers', type=int, default=8)
    a = ap.parse_args()
    parts = pd.read_csv(ROOT / 'data/processed/v5_fresh_parts.csv')
    pick = []
    for part in ['fresh_stack', 'holdout']:
        df = parts[(parts.part == part) & parts.clean].drop_duplicates('domain')
        for lab in [0, 1]:
            g = df[df.label == lab]; pick += g.sample(min(a.n // 2, len(g)), random_state=7).domain.tolist()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [d for d in dict.fromkeys(pick) if d not in cache]
    print('domains', len(set(pick)), 'to fetch', len(todo), flush=True)
    servers = bootstrap(); done = 0; t0 = time.time()

    def work(d):
        nonlocal done
        res = fetch(d, servers)
        with lock:
            cache[d] = res; done += 1
            if done % 100 == 0:
                CACHE.write_text(json.dumps(cache)); print(done, 'in', round(time.time() - t0), 's', flush=True)
    with ThreadPoolExecutor(a.workers) as ex: list(ex.map(work, todo))
    CACHE.write_text(json.dumps(cache))
    st = pd.Series([cache[d]['status'] for d in set(pick)]).value_counts().to_dict()
    print('status', st)


if __name__ == '__main__':
    main()
