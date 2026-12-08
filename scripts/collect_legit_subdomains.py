"""Legitimate SUBDOMAINS as hard negatives for v6 (plan day 1, task A1).

Why: in the fresh data 26% of phishing hosts have a subdomain and 0% of legitimate ones (Tranco lists bare
domains). The models can learn "subdomain = phishing", which hurts real QR codes (menu.restaurant.lt,
pay.provider.com, docs.company.com).

Source: Tranco "top-1m including subdomains" (popular fully-qualified hostnames), instead of crt.sh from the plan:
crt.sh answered most queries with HTTP 502, while Tranco's list is one download and ranks hosts people actually visit.

Kept: hosts that are a real subdomain of their registrable domain (Public Suffix List incl. private suffixes,
so alice.github.io counts as its own domain and is NOT a subdomain).
Kept only if the main (registrable) domain is itself in the normal Tranco top 200k (a popular site, not spam that
Tranco happens to see subdomains of).
Dropped:
- shared platforms / cloud / dynamic DNS where anyone can create a subdomain (phishing lives there too);
- any registrable domain in the fresh holdout (keeps v5/v6 metrics honest) or in PhiUSIIL test;
- any registrable domain seen in a phishing feed (any snapshot): could be a hacked site;
- gambling vocabulary (same rule as the v5 label cleaning);
- infrastructure noise: host > 50 chars, 5+ labels, a label > 20 chars, or > 30% digits (QR codes point at pages people open).
At most 8 subdomains per registrable domain, so no single company dominates.
Writes data/processed/v6_legit_subdomains.csv and reports/v6_subdomains_report.json.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import glob, json, re, zipfile
import pandas as pd
from src.preprocessing import extract

ROOT = Path(__file__).resolve().parents[1]
TARGET, PER_DOMAIN, TOP = 40_000, 8, 200_000
SHARED = ['amazonaws.com', 'cloudfront.net', 'azurewebsites.net', 'azureedge.net', 'windows.net', 'cloudapp.net',
          'googleusercontent.com', 'appspot.com', 'firebaseapp.com', 'web.app', 'herokuapp.com', 'herokudns.com',
          'netlify.app', 'netlify.com', 'vercel.app', 'pages.dev', 'workers.dev', 'r2.dev', 'b-cdn.net', 'github.io',
          'gitlab.io', 'blogspot.com', 'wordpress.com', 'wixsite.com', 'weebly.com', 'squarespace.com', 'webflow.io',
          'godaddysites.com', 'sharepoint.com', 'onrender.com', 'glitch.me', 'repl.co', 'replit.app', 'ngrok.io',
          'ngrok-free.app', 'ngrok.app', 'duckdns.org', 'no-ip.org', 'ddns.net', 'hopto.org', 'zapto.org', 'sytes.net',
          'myshopify.com', 'square.site', 'framer.app', 'ipfs.io', 'fastly.net', 'akamaized.net', 'edgekey.net',
          'akamaiedge.net', 'trafficmanager.net', 'cloudflare.net', 'digitaloceanspaces.com', 'linodeobjects.com',
          '000webhostapp.com', 'tumblr.com', 'substack.com', 'medium.com', 'notion.site', 'carrd.co', 'jimdosite.com',
          'mystrikingly.com', 'firebaseio.com', 'gappssmtp.com', 'canva-apps.cn', 'yolasite.com', 'site123.me', 'business.site', 'canva.site', 'gamma.site', 'typedream.app']
GAMBLING = re.compile(r'casino|slot|poker|judi|togel|gacor|jackpot|bet\d|\dbet|^bet|sbobet|1xbet|bookmaker|baccarat')


def main():
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco_subdomains.zip') as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'host'])
    tr['host'] = tr.host.astype(str).str.lower().str.strip('.')
    tr = tr[tr.host.str.count(r'\.') >= 2]
    tr['domain'] = tr.host.map(lambda h: extract(h).top_domain_under_public_suffix or h)
    tr = tr[(tr.host != tr.domain) & ~tr.host.str.startswith('www.')]

    parts = pd.read_csv(ROOT / 'data/processed/v5_fresh_parts.csv')
    banned = set(parts[parts.part == 'holdout'].domain) | set(pd.read_csv(ROOT / 'data/processed/test.csv').domain)
    feeds = set(parts[parts.label == 1].domain)
    for f in glob.glob(str(ROOT / 'data/raw/snapshots/*/phishtank.csv')):
        feeds |= {extract(str(u).split('/')[2] if '://' in str(u) else str(u)).top_domain_under_public_suffix for u in pd.read_csv(f).url}
    for f in glob.glob(str(ROOT / 'data/raw/snapshots/*/openphish.txt')):
        feeds |= {extract(u.split('/')[2]).top_domain_under_public_suffix for u in open(f).read().split() if '://' in u}
    shared = tr.domain.apply(lambda d: any(d == s or d.endswith('.' + s) for s in SHARED)) | tr.host.apply(lambda h: any(h.endswith('.' + s) for s in SHARED))
    steps = {'tranco_rows_with_subdomain': len(tr)}
    tr = tr[~shared]; steps['after_shared_platforms'] = len(tr)
    tr = tr[~tr.domain.isin(banned)]; steps['after_holdout_and_test_domains'] = len(tr)
    tr = tr[~tr.domain.isin(feeds)]; steps['after_phishing_feed_domains'] = len(tr)
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco.zip') as z:
        top = set(pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'd'], nrows=TOP).d.str.lower())
    tr = tr[tr.domain.isin(top)]; steps[f'main_domain_in_tranco_top_{TOP}'] = len(tr)
    tr = tr[~tr.host.str.contains(GAMBLING)]; steps['after_gambling'] = len(tr)
    # looks like something a person would open (a QR code target), not DNS/infrastructure noise
    human = (tr.host.str.len() <= 50) & (tr.host.str.count(r'\.') <= 3) & tr.host.str.split('.').map(lambda l: max(map(len, l)) <= 20) \
        & tr.host.map(lambda h: sum(c.isdigit() for c in h) / len(h) <= .3)
    tr = tr[human]; steps['after_human_facing_filter'] = len(tr)
    tr = tr.sort_values('rank').groupby('domain', sort=False).head(PER_DOMAIN); steps['after_cap_per_domain'] = len(tr)
    out = tr.sample(min(TARGET, len(tr)), random_state=6).sort_values('rank')
    pd.DataFrame({'url': 'https://' + out.host, 'host': out.host, 'domain': out.domain, 'label': 0, 'source': 'tranco_sub', 'rank': out['rank']}) \
        .to_csv(ROOT / 'data/processed/v6_legit_subdomains.csv', index=False)
    first = out.host.str.split('.').str[0]
    rep = {'steps': steps, 'kept': len(out), 'registrable_domains': int(out.domain.nunique()),
           'top_first_labels': first.value_counts().head(25).to_dict(), 'examples': out.sample(25, random_state=1).host.tolist()}
    (ROOT / 'reports/v6_subdomains_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
