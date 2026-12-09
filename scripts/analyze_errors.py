"""Error analysis and label-noise check for the live model (v6 ensemble + learned stage 2).

1. Label noise: the "legitimate" side of the fresh holdout comes from Tranco, which ranks traffic, not safety. Rules
   fixed BEFORE looking at model scores flag legitimate rows that are probably not safe sites:
     gambling / adult words, 4+ digits in a row in the name (888338666.xyz), the domain does not resolve two days
     later, or its HTTPS certificate is not trusted.
   We report the metrics on all rows AND without the suspect rows, and how common the flags are among the model's
   false alarms vs. among correctly passed legitimate rows. If the flags are far more common among false alarms,
   part of the "false alarms" are label noise rather than model errors.
2. Error analysis: the most confident false alarms and misses, each with how stage 2 built the score and a short
   reason category. Written to reports/error_analysis.json and scn/model/errors.json (shown on scn/errors.html).
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json, re
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score
from train_stage2 import context, stage2_proba, P, ROOT
from collect_legit_subdomains import GAMBLING

ADULT = re.compile(r'porn|xxx|sex|cock|escort|hentai|nude|cams?\b|onlyfans')
DIGITS = re.compile(r'\d{4,}')
REF = datetime(2026, 12, 7, tzinfo=timezone.utc)


def metrics(y, p, t=.5):
    pred = p >= t
    return {'rows': int(len(y)), 'f1': round(f1_score(y, pred), 3), 'auc': round(roc_auc_score(y, p), 3),
            'recall': round(float(pred[y == 1].mean()), 3), 'false_alarms': round(float(pred[y == 0].mean()), 4)}


def main():
    C = context(); frame = C['frame']
    tls = json.loads((ROOT / 'data/raw/tls_cache.json').read_text())
    rdap = json.loads((ROOT / 'data/raw/rdap_cache.json').read_text())
    parts = C['parts']; hold = parts[(parts.part == 'holdout') & parts.clean]
    F = frame(hold); F['p'] = stage2_proba(F); F['y'] = F.label.values
    m = json.load(open(ROOT / 'model/stage2.json')); w = dict(zip(m['features'], m['coef']))
    F['text'] = F.z * w['z']; F['context'] = sum(F[f] * w[f] for f in m['features'] if f != 'z')
    sld = F.domain.str.split('.').str[0]
    st = F.host.map(lambda h: tls.get(h, {}).get('status', 'missing'))
    reason = np.select([F.domain.str.contains(GAMBLING), F.domain.str.contains(ADULT), sld.str.contains(DIGITS), st == 'no_dns', st == 'untrusted'],
                       ['gambling words', 'adult words', '4+ digits in a row', 'does not resolve', 'untrusted HTTPS certificate'], '')
    F['suspect'] = np.where(F.y == 0, reason, '')
    legit = F[F.y == 0]; fa = legit.p >= .5
    noise = {'legit_rows': int(len(legit)), 'suspect_rows': int((legit.suspect != '').sum()),
             'suspect_share_among_false_alarms': round(float((legit[fa].suspect != '').mean()), 3),
             'suspect_share_among_correctly_passed': round(float((legit[~fa].suspect != '').mean()), 3),
             'reasons_among_false_alarms': legit[fa & (legit.suspect != '')].suspect.value_counts().to_dict(),
             'all_rows': metrics(F.y.values, F.p.values),
             'without_suspect_legit_rows': metrics(F[F.suspect == ''].y.values, F[F.suspect == ''].p.values)}

    def age(d):
        c = rdap.get(d, {})
        try: return (REF - datetime.fromisoformat(c['registered'].replace('Z', '+00:00'))).days
        except Exception: return None

    def why(r):
        if r.y == 0:
            if r.suspect: return 'probably mislabelled: ' + r.suspect
            if r.host != r.domain: return 'subdomain with a long or unusual name'
            if re.search(r'login|secure|account|verify|update|pay|bank|wallet', r.host): return 'legitimate site with phishing-like words'
            return 'unusual name (hyphens, digits or rare TLD)'
        a = age(r.domain)
        if a is not None and a > 730: return f'hacked or abused old site (domain {a // 365} years old)'
        if r.host != r.domain and r.ranked: return f'page on a popular platform ({r.domain})'
        return 'plain-looking name: nothing in the address gives it away'

    keep = ['host', 'domain', 'p', 'text', 'context', 'suspect', 'y', 'ranked']
    top_fa = legit[fa].nlargest(40, 'p'); ph = F[F.y == 1]; top_miss = ph[ph.p < .5].nsmallest(40, 'p')
    rows = lambda D: [{'host': r.host, 'score': round(float(r.p), 3), 'text': round(float(r.text), 2), 'popularity': round(float(r.context), 2), 'why': why(r)}
                      for r in D[keep].itertuples()]
    all_fa = legit[fa]; all_miss = ph[ph.p < .5]
    out = {'model': 'v6 ensemble + learned stage 2', 'set': 'fresh holdout (clean rows), threshold 0.5', 'label_noise': noise,
           'false_alarm_reasons': pd.Series([why(r) for r in all_fa[keep].itertuples()]).str.replace(r' \(.*', '', regex=True).str.replace(r'probably mislabelled: .*', 'probably mislabelled', regex=True).value_counts().to_dict(),
           'miss_reasons': pd.Series([why(r) for r in all_miss[keep].itertuples()]).str.replace(r' \(.*', '', regex=True).value_counts().to_dict(),
           'top_false_alarms': rows(top_fa), 'top_misses': rows(top_miss)}
    (ROOT / 'reports/error_analysis.json').write_text(json.dumps(out, indent=1))
    (ROOT / 'scn/model/errors.json').write_text(json.dumps(out, separators=(',', ':')))
    print(json.dumps({k: out[k] for k in ['label_noise', 'false_alarm_reasons', 'miss_reasons']}, indent=1))


if __name__ == '__main__':
    main()
