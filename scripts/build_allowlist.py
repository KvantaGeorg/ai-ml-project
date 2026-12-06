"""Known-domain allowlist for SCN (a product rule in front of the ML models, not a model).

Problem: the hostname models flag bare brand domains (google.com 0.87, amazon.com 0.73) because brand names are
the most common tokens inside phishing hostnames, and a model that only reads the string cannot tell the real
brand domain from a lookalike.

Rule (mirrored in scn/infer.js): if the host (without www.) IS the registrable domain and that domain is in the
Tranco top N, report it as a known popular domain. Subdomains (docs.google.com, x.github.io) still go to the
models, because phishing on hosted subdomains of big platforms is common. Link shorteners are excluded, because
the domain says nothing about where the link goes, and so are links that carry another address (google.com/url?q=…):
for those the app scores the destination instead.

Writes scn/model/allowlist.json and reports/allowlist_report.json.
Caveat for evaluation: the fresh set's legitimate rows were sampled from the same Tranco list (one band is the
top 10k), so fresh metrics WITH the allowlist are optimistic for that band. Model metrics are reported unchanged.
"""
import json
import re
from urllib.parse import unquote
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
TOP_N = 10_000
SHORTENERS = {'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd', 'buff.ly', 'rebrand.ly', 'cutt.ly',
              'shorturl.at', 'tiny.cc', 'rb.gy', 't.ly', 's.id', 'lnkd.in', 'qrco.de', 'bitly.com', 'v.gd',
              'shorte.st', 'adf.ly', 'bl.ink', 'short.io', 'tiny.one', 'urlz.fr', 'clck.ru', 'u.to', 'linktr.ee',
              'me-qr.com', 'qr-code-generator.com', 'go.link', 'surl.li', 'urlr.me', 'dub.sh', 'ln.run'}


def bare_host(url):
    host = url.split('://', 1)[-1].split('/', 1)[0].split('?', 1)[0].split('#', 1)[0].split('@')[-1].lower()
    host = host.split(':', 1)[0].rstrip('.')
    return host[4:] if host.startswith('www.') else host


def carries_url(url):
    """Mirror of embeddedTarget() in scn/infer.js: the link forwards to another full address (open redirect)."""
    rest = url.split('://', 1)[-1]
    rest = rest[len(rest.split('/', 1)[0].split('?', 1)[0]):]
    return bool(re.search(r'https?://', unquote(rest), re.I) or re.match(r'/amp/', rest, re.I))


def main():
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco.zip') as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'domain'], nrows=TOP_N)
    allow = sorted(set(tr.domain.str.lower()) - SHORTENERS)
    (ROOT / 'scn/model/allowlist.json').write_text(json.dumps({'source': f'Tranco top {TOP_N}', 'domains': allow},
                                                              separators=(',', ':')))
    allow = set(allow)

    def hit(df):
        hosts = df.url.map(bare_host)
        return (hosts == df.domain.str.lower()) & df.domain.str.lower().isin(allow) & ~df.url.map(carries_url)

    report = {'top_n': TOP_N, 'domains': len(allow), 'shorteners_excluded': sorted(SHORTENERS & set(tr.domain))}
    test = pd.read_csv(ROOT / 'data/processed/test.csv')
    h = hit(test)
    report['phiusiil_test'] = {'phishing_allowlisted': int((h & (test.label == 1)).sum()),
                               'legit_allowlisted': int((h & (test.label == 0)).sum()), 'rows': len(test)}

    fr = pd.read_csv(ROOT / 'reports/fresh_predictions.csv')
    fr['domain'] = pd.read_csv(ROOT / 'data/processed/fresh.csv').set_index('url').domain.reindex(fr.url).values
    h = hit(fr)
    model = (fr['Ensemble (calibrated)'] >= .5).astype(int)
    combined = model.where(~h, 0)
    leg = fr.label == 0
    report['fresh'] = {
        'phishing_allowlisted': int((h & ~leg).sum()), 'legit_allowlisted': int((h & leg).sum()),
        'legit_allowlisted_by_source': fr[h & leg].source.value_counts().to_dict(),
        'false_positives_fixed': int((h & leg & (model == 1)).sum()),
        'ensemble_f1': round(f1_score(fr.label, model), 4), 'with_allowlist_f1': round(f1_score(fr.label, combined), 4),
        'ensemble_fpr': round(float(model[leg].mean()), 4), 'with_allowlist_fpr': round(float(combined[leg].mean()), 4),
        'note': 'Optimistic: legitimate rows come from the same Tranco list (top10k band).'}
    (ROOT / 'reports/allowlist_report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
