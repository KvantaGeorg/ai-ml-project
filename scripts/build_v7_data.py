"""v7 training additions (all deduplicated by registrable domain, nothing from any test set):

1. Hard negatives: legitimate popular sites the deployed v6 gets WRONG. Tranco bare domains ranked 10k-300k,
   minus every domain in the fresh data (all parts), PhiUSIIL test, the subdomain set, any phishing feed/snapshot,
   gambling and shortener/platform domains. Scored with v6; those with v6 score >= 0.5 are hard negatives, plus an
   equal number of random easy ones so the model does not learn "rank 10k-300k = special".
2. New phishing: domains from the FIRST feed snapshot (7 Dec am) that are not in the fresh data, PhiUSIIL test or
   the subdomain set. The SECOND snapshot (8 Dec pm) is kept out completely: it is the temporal test for v7.
Writes data/processed/v7_hardneg.csv, data/processed/v7_new_phish.csv, reports/v7_data_report.json.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json, re, zipfile
import numpy as np
import pandas as pd
from evaluate_v3 import load, logits
from src.preprocessing import extract
from train_stage2 import host_of
from collect_legit_subdomains import SHARED, GAMBLING
from build_allowlist import SHORTENERS

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'data/processed'
AM, PM = ROOT / 'data/raw/snapshots/2026-12-07_am', ROOT / 'data/raw/snapshots/2026-12-08_pm'
dom = lambda u: extract(host_of(u)).top_domain_under_public_suffix or host_of(u)


def snapshot_urls(d):
    return pd.read_csv(d / 'phishtank.csv').url.astype(str).tolist() + [u for u in open(d / 'openphish.txt').read().split() if '://' in u]


def main():
    parts = pd.read_csv(P / 'v5_fresh_parts.csv'); test = pd.read_csv(P / 'test.csv'); subs = pd.read_csv(P / 'v6_legit_subdomains.csv')
    blocked = set(parts.domain) | set(test.domain) | set(subs.domain)
    am, pm = snapshot_urls(AM), snapshot_urls(PM)
    feed_domains = {dom(u) for u in am + pm}
    for f in ['train', 'val']:
        d = pd.read_csv(P / f'{f}.csv'); feed_domains |= set(d[d.label == 1].domain)

    # 1. hard negatives
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco.zip') as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'domain'], nrows=300_000)
    tr['domain'] = tr.domain.str.lower()
    tr = tr[(tr['rank'] > 10_000) & ~tr.domain.isin(blocked | feed_domains | set(SHORTENERS))]
    tr = tr[~tr.domain.str.contains(GAMBLING) & ~tr.domain.apply(lambda d: any(d == s or d.endswith('.' + s) for s in SHARED))]
    pool = tr.sample(60_000, random_state=7)
    ens = json.load(open(ROOT / 'model/ensemble.json'))
    pool['p_v6'] = 1 / (1 + np.exp(-(logits(load(), ('https://' + pool.domain).tolist()) @ np.array(ens['coef']) + ens['intercept'])))
    hard = pool[pool.p_v6 >= .5]
    easy = pool[pool.p_v6 < .5].sample(len(hard), random_state=7)
    hn = pd.concat([hard.assign(kind='hard'), easy.assign(kind='easy')])
    pd.DataFrame({'url': 'https://' + hn.domain, 'domain': hn.domain, 'label': 0, 'kind': hn.kind, 'rank': hn['rank'], 'p_v6': hn.p_v6.round(4)}) \
        .to_csv(P / 'v7_hardneg.csv', index=False)

    # 2. new phishing from the first snapshot only
    ph = pd.DataFrame({'url': am}); ph['domain'] = ph.url.map(dom)
    pm_domains = {dom(u) for u in pm}
    ph = ph[~ph.domain.isin(blocked) & ph.domain.notna()].drop_duplicates('domain')
    ph.assign(label=1, in_pm_too=ph.domain.isin(pm_domains)).to_csv(P / 'v7_new_phish.csv', index=False)

    rep = {'tranco_pool_scored': len(pool), 'v6_false_alarm_rate_in_pool': round(float((pool.p_v6 >= .5).mean()), 4),
           'hard_negatives': len(hard), 'easy_negatives': len(easy), 'hard_examples': hard.nlargest(20, 'p_v6').domain.tolist(),
           'new_phishing_domains_from_am_snapshot': len(ph), 'of_which_also_in_pm': int(ph.domain.isin(pm_domains).sum())}
    (ROOT / 'reports/v7_data_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
