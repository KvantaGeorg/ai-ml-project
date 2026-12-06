"""v4: re-fit the ensemble/calibration on half of the FRESH set, report on the other half.

Why: the v3 ensemble was calibrated on PhiUSIIL validation data. On the fresh (2026) set it is over-confident in
the middle (it says 0.70 where ~0.30 are phishing). Calibration has to be learned on data like the data it will see.

How (no test leakage):
- Split the fresh set 50/50 BY REGISTRABLE DOMAIN: "calib" half and "holdout" half.
- Candidates, compared by 5-fold grouped cross-validation INSIDE the calib half (log loss):
    v3      : the old stacking as is
    platt   : v3 logit -> logistic regression (slope + intercept)
    restack : logistic regression on the three model logits, fitted on the calib half
- The winner is refit on the whole calib half, then evaluated ONCE on the holdout half (and on PhiUSIIL test).
Caveat: the fresh set is 50/50 phishing/legit, so "70%" means 70% in a balanced world. Real QR traffic has far
less phishing, so real-world probabilities would be lower.

Writes model/ensemble.json (+ copy in scn/model), model/ensemble_v3.json (old), reports/metrics_v4.json,
reports/calibration_v4.png (+ copy in scn/model/calibration.png).
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import log_loss
from evaluate_v3 import load, logits, metrics, NAMES

ROOT = Path(__file__).resolve().parents[1]
BANDS = [0, .05, .2, .4, .6, .8, .95, 1.0001]


def sig(z): return 1 / (1 + np.exp(-z))


def reliability(y, p):
    rows = []
    for lo, hi in zip(BANDS[:-1], BANDS[1:]):
        m = (p >= lo) & (p < hi)
        rows.append({'band': f'{lo:.2f}-{min(hi, 1):.2f}', 'share': round(float(m.mean()), 3),
                     'predicted': round(float(p[m].mean()), 3) if m.any() else None,
                     'actual': round(float(y[m].mean()), 3) if m.any() else None})
    return rows


def main():
    old = json.load(open(ROOT / 'model/ensemble.json'))
    if 'v3' not in old.get('version', 'v3'):
        old = json.load(open(ROOT / 'model/ensemble_v3.json'))
    else:
        old['version'] = 'v3'
        json.dump(old, open(ROOT / 'model/ensemble_v3.json', 'w'), indent=2)
    w3, b3 = np.array(old['coef']), old['intercept']
    v3 = lambda L: L @ w3 + b3

    models = load()
    fresh = pd.read_csv(ROOT / 'data/processed/fresh.csv')
    test = pd.read_csv(ROOT / 'data/processed/test.csv')
    Lf, Lt = logits(models, fresh.url.tolist()), logits(models, test.url.tolist())
    cal_idx, hold_idx = next(GroupShuffleSplit(1, test_size=.5, random_state=0).split(fresh, groups=fresh.domain))
    Lc, yc, gc = Lf[cal_idx], fresh.label.values[cal_idx], fresh.domain.values[cal_idx]

    def fit(name, L, y):
        if name == 'v3': return lambda X: sig(v3(X))
        if name == 'platt':
            m = LogisticRegression(C=1e4).fit(v3(L)[:, None], y); return lambda X: m.predict_proba(v3(X)[:, None])[:, 1]
        m = LogisticRegression(C=1.0).fit(L, y); fit.restack = m; return lambda X: m.predict_proba(X)[:, 1]

    cv = {}
    for name in ['v3', 'platt', 'restack']:
        losses = []
        for tr, va in GroupKFold(5).split(Lc, yc, gc):
            losses.append(log_loss(yc[va], np.clip(fit(name, Lc[tr], yc[tr])(Lc[va]), 1e-6, 1 - 1e-6)))
        cv[name] = round(float(np.mean(losses)), 4)
    best = min(cv, key=cv.get)
    final = fit(best, Lc, yc)
    if best == 'restack':
        m = fit.restack; coef, intercept = m.coef_[0].tolist(), float(m.intercept_[0])
    elif best == 'platt':
        pm = LogisticRegression(C=1e4).fit(v3(Lc)[:, None], yc); a, c = float(pm.coef_[0][0]), float(pm.intercept_[0])
        coef, intercept = (w3 * a).tolist(), b3 * a + c
    else:
        coef, intercept = w3.tolist(), b3

    yh, Lh = fresh.label.values[hold_idx], Lf[hold_idx]
    out = {'version': 'v4', 'chosen': best, 'cv_log_loss_on_calib_half': cv,
           'split': {'calib_rows': len(cal_idx), 'holdout_rows': len(hold_idx), 'by': 'registrable domain', 'seed': 0},
           'weights': dict(zip(NAMES, np.round(coef, 3).tolist())), 'intercept': round(intercept, 3),
           'holdout': {'v3': metrics(yh, sig(v3(Lh))), 'v4': metrics(yh, final(Lh)),
                       **{n: metrics(yh, sig(Lh[:, i])) for i, n in enumerate(NAMES)}},
           'holdout_reliability': {'v3': reliability(yh, sig(v3(Lh))), 'v4': reliability(yh, final(Lh))},
           'phiusiil_test': {'v3': metrics(test.label.values, sig(v3(Lt))), 'v4': metrics(test.label.values, final(Lt))},
           'note': 'fresh set is 50/50; real-world phishing share is lower, so real probabilities would be lower too'}
    json.dump({'version': 'v4', 'features': NAMES, 'coef': coef, 'intercept': intercept,
               'fitted_on': f'{best} on the calib half of the fresh set (split by domain, seed 0)'},
              open(ROOT / 'model/ensemble.json', 'w'), indent=2)
    shutil.copy(ROOT / 'model/ensemble.json', ROOT / 'scn/model/ensemble.json')
    (ROOT / 'reports/metrics_v4.json').write_text(json.dumps(out, indent=2))

    fig, ax = plt.subplots(figsize=(5.2, 4.3))
    for lab, p in [('v3 (calibrated on PhiUSIIL)', sig(v3(Lh))), ('v4 (calibrated on fresh calib half)', final(Lh))]:
        edges = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
        xs = [p[idx == k].mean() for k in range(10) if (idx == k).sum() > 20]
        ys = [yh[idx == k].mean() for k in range(10) if (idx == k).sum() > 20]
        ax.plot(xs, ys, marker='o', ms=3, label=f'{lab}, ECE {metrics(yh, p)["ece"]:.3f}')
    ax.plot([0, 1], [0, 1], 'k--', lw=.8)
    ax.set(title='Calibration on the fresh holdout half', xlabel='predicted probability', ylabel='observed phishing fraction')
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(ROOT / 'reports/calibration_v4.png', dpi=150)
    shutil.copy(ROOT / 'reports/calibration_v4.png', ROOT / 'scn/model/calibration.png')

    print('CV log loss', cv, '-> chosen', best, 'weights', out['weights'], 'intercept', out['intercept'])
    for k in ['v3', 'v4']:
        h, t = out['holdout'][k], out['phiusiil_test'][k]
        print(f"{k}: holdout F1 {h['f1']:.3f} AUC {h['roc_auc']:.3f} FPR {h['false_positive_rate']:.3f} ECE {h['ece']:.3f} | "
              f"PhiUSIIL test F1 {t['f1']:.3f} AUC {t['roc_auc']:.3f} ECE {t['ece']:.3f}")
    for k in ['v3', 'v4']:
        print(k, [(r['band'], r['share'], r['predicted'], r['actual']) for r in out['holdout_reliability'][k]])


if __name__ == '__main__':
    main()
