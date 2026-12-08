"""Known-domain allowlist for SCN (a product rule in front of the ML models, not a model).

Problem: the hostname models flag bare brand domains (google.com 0.87, amazon.com 0.73) because brand names are
the most common tokens inside phishing hostnames, and a model that only reads the string cannot tell the real
brand domain from a lookalike.

Rule (mirrored in scn/infer.js): if the host (without www.) IS the registrable domain and that domain is in the
Tranco top N, report it as a known popular domain. Subdomains (docs.google.com, x.github.io) still go to the
models, because phishing on hosted subdomains of big platforms is common. Link shorteners are excluded, because
the domain says nothing about where the link goes, and so are links that carry another address (google.com/url?q=…):
for those the app scores the destination instead.

Regional extension (v6): the app is demonstrated and used in Lithuania, and only 10 .lt domains are in the global
top 10k (swedbank.lt is #21,672). Added: .lt domains in the Tranco top 300k, plus a short hand-checked list of key
Lithuanian services (banks, post, shops, state portals, universities) that must also be in the Tranco top 1M.
Regional domains are dropped if they appear in any phishing data we have (PhiUSIIL, fresh feeds, snapshots) or
match the gambling rule. Same bare-domain-only rule as the global list.

Subdomain trust (v6): a subdomain of a known domain (ib.swedbank.lt) is also known, UNLESS the domain is one where
we have seen phishing on a subdomain in any of our phishing data (google.com via Sites/Forms, weebly.com, adobe.com,
sharepoint.com…) or it is a shared hosting/cloud platform (SHARED in collect_legit_subdomains.py). Those domains are
listed in no_subdomain_trust and their subdomains still go to the models. Platforms that give every user their own
registrable domain (x.github.io, x.blogspot.com) are already handled by the Public Suffix List.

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
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
TOP_N = 10_000
SHORTENERS = {'bit.ly', 'tinyurl.com', 't.co', 'goo.gl', 'ow.ly', 'is.gd', 'buff.ly', 'rebrand.ly', 'cutt.ly',
              'shorturl.at', 'tiny.cc', 'rb.gy', 't.ly', 's.id', 'lnkd.in', 'qrco.de', 'bitly.com', 'v.gd',
              'shorte.st', 'adf.ly', 'bl.ink', 'short.io', 'tiny.one', 'urlz.fr', 'clck.ru', 'u.to', 'linktr.ee',
              'me-qr.com', 'qr-code-generator.com', 'go.link', 'surl.li', 'urlr.me', 'dub.sh', 'ln.run'}


REGIONAL_TLD, REGIONAL_TOP = 'lt', 300_000
CURATED_LT = ['swedbank.lt', 'seb.lt', 'luminor.lt', 'siauliubankas.lt', 'artea.lt', 'citadele.lt', 'medicinosbankas.lt',
              'paysera.com', 'paysera.lt', 'revolut.com', 'post.lt', 'lpexpress.lt', 'omniva.lt', 'dpd.lt', 'ltg.lt',
              'rimi.lt', 'maxima.lt', 'iki.lt', 'lidl.lt', 'senukai.lt', 'pigu.lt', 'varle.lt', 'telia.lt', 'bite.lt',
              'tele2.lt', 'ignitis.lt', 'epaslaugos.lt', 'sodra.lt', 'vmi.lt', 'lrv.lt', 'lrs.lt', 'regitra.lt',
              'registrucentras.lt', 'esveikata.lt', 'vilnius.lt', 'kaunas.lt', 'ktu.edu', 'ktu.lt', 'vu.lt', 'vdu.lt',
              'vilniustech.lt', 'lsmu.lt', 'ism.lt', 'lrt.lt', 'delfi.lt', '15min.lt', 'lrytas.lt', 'bolt.eu']
GAMBLING = re.compile(r'casino|slot|poker|bet|lazyb|loto|toto|kazino')


def bare_host(url):
    host = url.split('://', 1)[-1].split('/', 1)[0].split('?', 1)[0].split('#', 1)[0].split('@')[-1].lower()
    host = host.split(':', 1)[0].rstrip('.')
    return host[4:] if host.startswith('www.') else host


def carries_url(url):
    """Mirror of embeddedTarget() in scn/infer.js: the link forwards to another full address (open redirect)."""
    rest = url.split('://', 1)[-1]
    rest = rest[len(rest.split('/', 1)[0].split('?', 1)[0]):]
    return bool(re.search(r'https?://', unquote(rest), re.I) or re.match(r'/amp/', rest, re.I))


def phishing_hosts():
    """(host without www., registrable domain) of every phishing URL we have."""
    import glob
    from src.preprocessing import extract
    urls = []
    for f in ['data/processed/train.csv', 'data/processed/val.csv', 'data/processed/test.csv', 'data/processed/fresh.csv']:
        d = pd.read_csv(ROOT / f); urls += d[d.label == 1].url.astype(str).tolist()
    for f in glob.glob(str(ROOT / 'data/raw/snapshots/*/phishtank.csv')): urls += pd.read_csv(f).url.astype(str).tolist()
    for f in glob.glob(str(ROOT / 'data/raw/snapshots/*/openphish.txt')): urls += open(f).read().split()
    out = set()
    for u in urls:
        h = bare_host(u); out.add((h, extract(h).top_domain_under_public_suffix))
    return out


def phishing_domains():
    return {d for _, d in phishing_hosts()}


def regional_domains(global_allow):
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco.zip') as z:
        full = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'domain'])
    full['domain'] = full.domain.str.lower(); rank = dict(zip(full.domain, full['rank']))
    top = set(full[(full['rank'] <= REGIONAL_TOP) & full.domain.str.endswith('.' + REGIONAL_TLD)].domain)
    curated = {d for d in CURATED_LT if d in rank}
    cand = (top | curated) - global_allow - SHORTENERS
    phish = phishing_domains()
    dropped = {'in_phishing_data': sorted(cand & phish), 'gambling': sorted(d for d in cand if GAMBLING.search(d))}
    keep = sorted(cand - phish - set(dropped['gambling']))
    return keep, {'tld': REGIONAL_TLD, 'top': REGIONAL_TOP, 'added': len(keep), 'from_tranco_top': len(top - global_allow),
                  'curated_found': len(curated), 'curated_not_in_tranco_1m': sorted(set(CURATED_LT) - curated), 'dropped': dropped}


def main():
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco.zip') as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'domain'], nrows=TOP_N)
    allow = sorted(set(tr.domain.str.lower()) - SHORTENERS)
    regional, reg_report = regional_domains(set(allow))
    from collect_legit_subdomains import SHARED
    every = set(allow) | set(regional)
    sub_phish = sorted({d for h, d in phishing_hosts() if d in every and h != d})
    no_sub = sorted(set(sub_phish) | (set(SHARED) & every))
    (ROOT / 'scn/model/allowlist.json').write_text(json.dumps({'source': f'Tranco top {TOP_N} + popular .{REGIONAL_TLD} domains',
                                                               'domains': allow, 'regional': regional, 'no_subdomain_trust': no_sub}, separators=(',', ':')))
    allow = set(allow) | set(regional)

    def hit(df):
        hosts = df.url.map(bare_host)
        return (hosts == df.domain.str.lower()) & df.domain.str.lower().isin(allow) & ~df.url.map(carries_url)

    report = {'top_n': TOP_N, 'domains': len(allow), 'regional': reg_report, 'no_subdomain_trust': {'count': len(no_sub), 'from_phishing_data': len(sub_phish), 'examples': no_sub[:40]}, 'shorteners_excluded': sorted(SHORTENERS & set(tr.domain))}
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
