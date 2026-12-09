"""Learned deep check v2: what the live check adds on top of the address score (v6 ensemble + stage 2).

Facts (the same ones /api/check shows):
  - HTTPS certificate (data/raw/tls_cache.json, scripts/collect_tls.py): trusted?, issued by a free automated CA
    (Let's Encrypt, Google Trust Services, ZeroSSL, cPanel, Cloudflare) or a paid one?, certificate age.
  - Domain age from RDAP (data/raw/rdap_cache.json), known for ~1.2k domains only.
Three logistic regressions (cert, cert_age, age), fitted on fresh_stack and evaluated once on the holdout (different domains):
  cert      = stage-2 logit + certificate facts                       (used when the domain age is unknown)
  cert_age  = stage-2 logit + certificate facts + domain age           (used when the age is known)
Only hosts that answered the TLS probe are used: a phishing domain that no longer resolves two days later was
probably taken down, and learning "does not resolve = phishing" would be a takedown artefact.
The old age-only model is kept in scripts/train_deepcheck_v1.py.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json, shutil
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from evaluate_v3 import metrics
from train_stage2 import context, ROOT

REF = datetime(2026, 12, 7, tzinfo=timezone.utc)
FREE_CA = ["Let's Encrypt", 'Google Trust Services', 'ZeroSSL GmbH', 'cPanel, Inc.', 'Cloudflare, Inc.']
CERT = ['s2_logit', 'tls_ok', 'untrusted', 'free_ca', 'log_cert_days']
AGE = ['log_age_days', 'age_lt_30d', 'age_lt_1y']


def build(df, frame, tls, rdap):
    F = frame(df); m = json.load(open(ROOT / 'model/stage2.json'))
    F['s2_logit'] = F[m['features']].values @ np.array(m['coef']) + m['intercept']
    t = F.host.map(lambda h: tls.get(h, {}))
    st = t.map(lambda x: x.get('status'))
    F['tls_ok'] = (st == 'ok').astype(float); F['untrusted'] = (st == 'untrusted').astype(float)
    F['free_ca'] = t.map(lambda x: float(x.get('status') == 'ok' and x.get('issuer') in FREE_CA))
    F['log_cert_days'] = t.map(lambda x: np.log1p(x['days']) if x.get('status') == 'ok' else 0.0)
    F['answered'] = st.isin(['ok', 'untrusted', 'no_https'])

    def age(d):
        c = rdap.get(d, {})
        if c.get('status') != 'ok' or not c.get('registered'): return np.nan
        try: return max(0, (REF - datetime.fromisoformat(c['registered'].replace('Z', '+00:00'))).days)
        except Exception: return np.nan
    a = F.domain.map(age)
    F['age_known'] = a.notna(); F['log_age_days'] = np.log1p(a.fillna(0)); F['age_lt_30d'] = (a < 30).astype(float); F['age_lt_1y'] = (a < 365).astype(float)
    return F


def fit_eval(Fs, Fh, feats):
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(Fs[feats].values, Fs.label.values)
    base = LogisticRegression(C=1.0).fit(Fs[['s2_logit']].values, Fs.label.values)
    return lr, {'fit_rows': len(Fs), 'eval_rows': len(Fh), 'weights': dict(zip(feats, np.round(lr.coef_[0], 3).tolist())),
                'address_only': metrics(Fh.label.values, base.predict_proba(Fh[['s2_logit']].values)[:, 1]),
                'with_deep_check': metrics(Fh.label.values, lr.predict_proba(Fh[feats].values)[:, 1])}


def main():
    C = context(); parts = C['parts']
    tls = json.loads((ROOT / 'data/raw/tls_cache.json').read_text()); rdap = json.loads((ROOT / 'data/raw/rdap_cache.json').read_text())
    S = build(parts[(parts.part == 'fresh_stack') & parts.clean], C['frame'], tls, rdap)
    H = build(parts[(parts.part == 'holdout') & parts.clean], C['frame'], tls, rdap)
    S, H = S[S.answered], H[H.answered]
    out, models = {'answered_share_holdout': None}, {}
    for name, feats, sel in [('cert', CERT, lambda D: D), ('cert_age', CERT + AGE, lambda D: D[D.age_known]), ('age', ['s2_logit'] + AGE, lambda D: D[D.age_known])]:
        lr, res = fit_eval(sel(S), sel(H), feats); out[name] = res
        models[name] = {'features': feats, 'coef': lr.coef_[0].tolist(), 'intercept': float(lr.intercept_[0]), 'fit_phishing_share': float(sel(S).label.mean())}
        a, b = res['address_only'], res['with_deep_check']
        print(f"{name:9s} fit {res['fit_rows']:5d} eval {res['eval_rows']:5d} | address only AUC {a['roc_auc']:.3f} F1 {a['f1']:.3f} FPR {a['false_positive_rate']:.3f} rec {a['recall']:.3f}"
              f" | + deep check AUC {b['roc_auc']:.3f} F1 {b['f1']:.3f} FPR {b['false_positive_rate']:.3f} rec {b['recall']:.3f} | {res['weights']}")
    out['answered_share_holdout'] = None
    (ROOT / 'reports/deepcheck_metrics.json').write_text(json.dumps(out, indent=2))
    # Result (9 Dec): certificate facts add nothing on top of stage 2 (AUC 0.959 -> 0.959), domain age adds a little.
    # The page uses only the 'age' model; 'cert' is kept in the report as a negative result.
    json.dump({'version': 2, 'base': 'stage 2 logit', 'use': 'age', 'free_ca': FREE_CA, 'models': {'age': models['age']},
               'fitted_on': 'fresh_stack hosts that answered a TLS probe on 2026-12-09; cert_age only where RDAP gave a registration date'},
              open(ROOT / 'model/deepcheck.json', 'w'), indent=2)
    shutil.copy(ROOT / 'model/deepcheck.json', ROOT / 'scn/model/deepcheck.json')


if __name__ == '__main__':
    main()
