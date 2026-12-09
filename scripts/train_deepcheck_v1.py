"""Learned deep check: does domain age (RDAP) add information on top of the hostname ensemble?

Features: ensemble logit (deployed models), log(1 + age in days), "registered < 30 days", "< 1 year", and flags for
"no RDAP for this TLD" / "lookup failed". A logistic regression is fitted on the fresh_stack sample and evaluated
once on the holdout sample (different domains).
If it helps, model/deepcheck.json is written and SCN shows an "updated risk" after the deep check.
Reference date for ages: the day the fresh set was collected (2026-12-07).
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import shutil
from datetime import datetime, timezone
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from evaluate_v3 import load, logits, metrics

ROOT = Path(__file__).resolve().parents[1]
REF = datetime(2026, 12, 7, tzinfo=timezone.utc)
FEATURES = ['ensemble_logit', 'log_age_days', 'age_lt_30d', 'age_lt_1y']


def features(df, cache, ens, L):
    rows = []
    for (_, r), z in zip(df.iterrows(), L @ np.array(ens['coef']) + ens['intercept']):
        c = cache.get(r.domain, {'status': 'missing'}); age = None
        if c['status'] == 'ok' and c.get('registered'):
            try: age = max(0, (REF - datetime.fromisoformat(c['registered'].replace('Z', '+00:00'))).days)
            except Exception: age = None
        rows.append([z, np.log1p(age) if age is not None else 0.0, float(age is not None and age < 30),
                     float(age is not None and age < 365), float(age is None)])
    return np.array(rows)


def main():
    cache = json.loads((ROOT / 'data/raw/rdap_cache.json').read_text())
    parts = pd.read_csv(ROOT / 'data/processed/v5_fresh_parts.csv')
    parts = parts[parts.domain.isin(cache) & parts.clean].drop_duplicates('domain')
    ens = json.load(open(ROOT / 'model/ensemble.json')); models = load()
    out = {'ensemble_version': ens.get('version'), 'rdap_status': pd.Series([cache[d]['status'] for d in parts.domain]).value_counts().to_dict()}
    data = {}
    for part in ['fresh_stack', 'holdout']:
        df = parts[parts.part == part]; L = logits(models, df.url.tolist())
        data[part] = (features(df, cache, ens, L), df.label.values)
    # Fit and apply ONLY where the age is known. "Age unknown" mostly means a ccTLD without RDAP, and in this sample
    # legitimate Tranco sites are more often on such ccTLDs: learning from that would be a dataset artefact.
    Xs, ys = data['fresh_stack']; Xh_all, yh_all = data['holdout']
    unk_s = Xs[:, 4] == 1; Xs, ys = Xs[~unk_s][:, :4], ys[~unk_s]
    known_age = Xh_all[:, 4] == 0
    out['unknown_age_by_label_fit'] = {'legit': float(unk_s[data['fresh_stack'][1] == 0].mean()), 'phishing': float(unk_s[data['fresh_stack'][1] == 1].mean())}
    Xh, yh = Xh_all[known_age][:, :4], yh_all[known_age]
    fused = LogisticRegression(C=1.0, max_iter=1000).fit(Xs, ys)
    base = LogisticRegression(C=1.0).fit(Xs[:, :1], ys)  # same refit on the hostname logit only, for a fair comparison
    ph, pb = fused.predict_proba(Xh)[:, 1], base.predict_proba(Xh[:, :1])[:, 1]
    out.update({'rows': {'fit': len(ys), 'eval': len(yh)}, 'age_known_share_eval': float(known_age.mean()),
                'weights': dict(zip(FEATURES, np.round(fused.coef_[0], 3).tolist())), 'intercept': round(float(fused.intercept_[0]), 3),
                'eval_hostname_only': metrics(yh, pb), 'eval_hostname_plus_age': metrics(yh, ph),
                'median_age_days_eval': {'phishing': float(np.median(np.expm1(Xh[yh == 1, 1]))), 'legit': float(np.median(np.expm1(Xh[yh == 0, 1])))}})
    (ROOT / 'reports/deepcheck_metrics.json').write_text(json.dumps(out, indent=2))
    a, b = out['eval_hostname_only'], out['eval_hostname_plus_age']
    print(json.dumps({k: out[k] for k in ['rows', 'age_known_share_eval', 'unknown_age_by_label_fit', 'weights', 'median_age_days_eval']}, indent=1))
    print(f"hostname only : F1 {a['f1']:.3f} AUC {a['roc_auc']:.3f} FPR {a['false_positive_rate']:.3f} recall {a['recall']:.3f} ECE {a['ece']:.3f}")
    print(f"+ domain age  : F1 {b['f1']:.3f} AUC {b['roc_auc']:.3f} FPR {b['false_positive_rate']:.3f} recall {b['recall']:.3f} ECE {b['ece']:.3f}")
    json.dump({'features': FEATURES, 'coef': fused.coef_[0].tolist(), 'intercept': float(fused.intercept_[0]), 'fit_phishing_share': float(ys.mean()),
               'ensemble_version': ens.get('version'), 'fitted_on': 'fresh_stack sample, only domains with a known RDAP registration date; apply only when the age is known'},
              open(ROOT / 'model/deepcheck.json', 'w'), indent=2)
    shutil.copy(ROOT / 'model/deepcheck.json', ROOT / 'scn/model/deepcheck.json')


if __name__ == '__main__':
    main()
