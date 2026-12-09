"""Turn "Wrong result?" answers into training CANDIDATES. Nothing a user says is trusted on its own.

Per site (hostname), from data/raw/feedback.jsonl:
  votes     = different people (voter ids; one answer per person per site per day is enforced by the server)
  burst     = 20+ answers for one site on one day  -> review (looks like a campaign, not like normal use)
  conflict  = both answers, minority >= 25%        -> review
Then, by the majority answer:
  "phishing" -> ACCEPT if an independent source agrees: the site is in a phishing feed (PhishTank/OpenPhish files,
                our snapshots, training phishing) or the domain is < 30 days old (RDAP). Otherwise review.
  "safe"     -> the risky direction (an attacker would vote "safe" on their own phishing site):
                REJECT if any phishing feed lists it; ACCEPT only if the domain is in the Tranco top 100k AND at least
                3 different people said so; otherwise review.
Sites whose registrable domain is in any test set are REJECTED (never let feedback leak into evaluation).
Accepted sites give ONE training row each, however many votes they got (a cap on influence).

Output: data/processed/feedback_accepted.csv (url, domain, label, votes, reason), reports/feedback_review.csv
(for a person to look at), reports/feedback_summary.json.
--live also asks the live OpenPhish feed and RDAP (rdap.org) for sites without cached facts.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, glob, json, urllib.request, zipfile
from datetime import datetime, timezone
import pandas as pd
from src.preprocessing import extract

ROOT = Path(__file__).resolve().parents[1]; P = ROOT / 'data/processed'
dom = lambda h: extract(h).top_domain_under_public_suffix or h
host_of = lambda u: str(u).split('://', 1)[-1].split('/', 1)[0].split(':', 1)[0].lower().removeprefix('www.')


def phishing_hosts(live):
    hosts = set()
    for f in glob.glob(str(ROOT / 'data/raw/snapshots/*/phishtank.csv')) + [str(ROOT / 'data/raw/fresh/phishtank.csv')]:
        hosts |= set(pd.read_csv(f).url.map(host_of))
    for f in glob.glob(str(ROOT / 'data/raw/snapshots/*/openphish.txt')) + [str(ROOT / 'data/raw/fresh/openphish.txt')]:
        hosts |= {host_of(u) for u in open(f).read().split() if '://' in u}
    for f in ['train.csv', 'val.csv']:
        d = pd.read_csv(P / f); hosts |= set(d[d.label == 1].url.map(host_of))
    if live:
        try:
            feed = urllib.request.urlopen('https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt', timeout=15).read().decode()
            hosts |= {host_of(u) for u in feed.split() if '://' in u}
        except Exception as e: print('OpenPhish live feed failed:', e)
    return hosts


def age_days(domain, cache, live):
    c = cache.get(domain)
    if (not c or c.get('status') != 'ok') and live:
        try:
            j = json.load(urllib.request.urlopen(urllib.request.Request('https://rdap.org/domain/' + domain, headers={'Accept': 'application/rdap+json'}), timeout=10))
            ev = next((e for e in j.get('events', []) if e.get('eventAction') == 'registration'), None)
            c = {'status': 'ok', 'registered': ev['eventDate']} if ev else {'status': 'no_date'}
        except Exception: c = {'status': 'failed'}
        cache[domain] = c
    if not c or not c.get('registered'): return None
    return (datetime.now(timezone.utc) - datetime.fromisoformat(c['registered'].replace('Z', '+00:00'))).days


def decide(g, feeds, rank, test_domains, cache, live):
    host = g.host.iloc[0]; d = dom(host)
    votes = g.groupby('label').apply(lambda x: x[['voter', 'day']].drop_duplicates().shape[0], include_groups=False).to_dict()
    n = sum(votes.values()); label = max(votes, key=votes.get); minority = n - votes[label]
    burst = int(g.groupby('day').size().max())
    base = {'host': host, 'domain': d, 'label': label, 'votes_safe': votes.get('safe', 0), 'votes_phishing': votes.get('phishing', 0)}
    if d in test_domains: return {**base, 'decision': 'reject', 'reason': 'domain is in a test set'}
    if burst >= 20: return {**base, 'decision': 'review', 'reason': f'burst: {burst} answers on one day'}
    # exact host only: phishing on sites.google.com must not make google.com "listed"
    in_feed = host in feeds
    if label == 'safe' and in_feed: return {**base, 'decision': 'reject', 'reason': 'said safe, but a phishing feed lists it (possible poisoning)'}
    if minority and minority / n >= .25: return {**base, 'decision': 'review', 'reason': f'people disagree ({votes})'}
    if label == 'phishing':
        if in_feed: return {**base, 'decision': 'accept', 'reason': 'listed in a phishing feed'}
        a = age_days(d, cache, live)
        if a is not None and a < 30: return {**base, 'decision': 'accept', 'reason': f'domain registered {a} days ago'}
        return {**base, 'decision': 'review', 'reason': 'no independent confirmation'}
    r = rank.get(d)
    if r and r <= 100_000 and n >= 3: return {**base, 'decision': 'accept', 'reason': f'Tranco #{r}, {n} different people'}
    if r and r <= 100_000: return {**base, 'decision': 'review', 'reason': f'Tranco #{r}, but only {n} person(s)'}
    return {**base, 'decision': 'review', 'reason': 'not a popular site: needs a person to check'}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--live', action='store_true'); ap.add_argument('--input', default=str(ROOT / 'data/raw/feedback.jsonl'))
    a = ap.parse_args(); fb = pd.read_json(a.input, lines=True)
    if 'voter' not in fb: fb['voter'] = None
    fb['voter'] = fb.voter.fillna(fb.index.to_series().astype(str))  # answers from before voter ids: count each once
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco.zip') as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'domain'], nrows=1_000_000)
    rank = dict(zip(tr.domain.str.lower(), tr['rank']))
    parts = pd.read_csv(P / 'v5_fresh_parts.csv')
    test_domains = set(parts[parts.part == 'holdout'].domain) | set(pd.read_csv(P / 'test.csv').domain)
    cache_path = ROOT / 'data/raw/rdap_cache.json'; cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    feeds = phishing_hosts(a.live)
    res = pd.DataFrame([decide(g, feeds, rank, test_domains, cache, a.live) for _, g in fb.groupby('host')])
    if a.live: cache_path.write_text(json.dumps(cache))
    acc = res[res.decision == 'accept']
    pd.DataFrame({'url': 'https://' + acc.host, 'domain': acc.domain, 'label': (acc.label == 'phishing').astype(int),
                  'votes': acc.votes_safe + acc.votes_phishing, 'reason': acc.reason, 'source': 'user_feedback'}).to_csv(P / 'feedback_accepted.csv', index=False)
    res[res.decision == 'review'].to_csv(ROOT / 'reports/feedback_review.csv', index=False)
    summary = {'answers': len(fb), 'sites': len(res), 'decisions': res.decision.value_counts().to_dict(),
               'reasons': {k: g.reason.str.replace(r'\d+', 'N', regex=True).value_counts().to_dict() for k, g in res.groupby('decision')}}
    (ROOT / 'reports/feedback_summary.json').write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == '__main__':
    main()
