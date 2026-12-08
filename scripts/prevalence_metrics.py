"""What the deployed model's numbers mean in the real world, where phishing is RARE (plan day 1, task B1).

The fresh holdout is ~50% phishing. A real user's QR scans are mostly legitimate: we assume 1-5% phishing (π).
Recall and the false-alarm rate do not depend on π, but precision and "how many false alarms will I see" do:
  precision(π)            = π·recall / (π·recall + (1-π)·FPR)
  false alarms per 1000   = 1000·(1-π)·FPR        missed phishing per 1000 = 1000·π·(1-recall)
Also checks the prior shift for the UI: the ensemble was fitted on fresh_stack (51% phishing), so its probability
answers "if half of all links were phishing". Adding log(π/(1-π)) - logit(0.51) to the logit re-states it for π.
We verify that on the holdout by re-weighting legitimate rows so phishing makes up π (reliability per band).
Also measures v5's false-alarm rate on the new legitimate-subdomain set (the problem v6 should fix).
Saves holdout predictions (reports/holdout_predictions_v5.csv) so later scripts do not recompute them.
Writes reports/prevalence_v5.json.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
import numpy as np
import pandas as pd
from evaluate_v3 import load, logits

ROOT = Path(__file__).resolve().parents[1]
PIS, THRESHOLDS = [.01, .03, .05], [.15, .3, .5, .7]
logit = lambda p: np.log(p / (1 - p))
sig = lambda z: 1 / (1 + np.exp(-z))


def main():
    ens = json.load(open(ROOT / 'model/ensemble.json')); models = load()
    score = lambda urls: logits(models, urls) @ np.array(ens['coef']) + ens['intercept']
    parts = pd.read_csv(ROOT / 'data/processed/v5_fresh_parts.csv')
    hold = parts[parts.part == 'holdout'].copy()
    hold['z'] = score(hold.url.tolist()); hold['p'] = sig(hold.z)
    hold[['url', 'domain', 'label', 'z', 'p']].to_csv(ROOT / 'reports/holdout_predictions_v5.csv', index=False)
    y, p = hold.label.values, hold.p.values
    prior_fit = float(parts[parts.part == 'fresh_stack'].label.mean())

    res = {'model': ens.get('version', 'v5'), 'holdout_rows': len(hold), 'holdout_phishing_share': float(y.mean()),
           'ensemble_fitted_at_phishing_share': prior_fit, 'by_prevalence': {}, 'prior_shift': {}}
    for pi in PIS:
        rows = {}
        for t in THRESHOLDS:
            rec, fpr = float((p[y == 1] >= t).mean()), float((p[y == 0] >= t).mean())
            prec = pi * rec / (pi * rec + (1 - pi) * fpr) if rec + fpr else None
            rows[str(t)] = {'recall': round(rec, 3), 'false_alarm_rate': round(fpr, 4), 'precision': round(prec, 3),
                            'false_alarms_per_1000_scans': round(1000 * (1 - pi) * fpr, 1),
                            'caught_per_1000_scans': round(1000 * pi * rec, 1), 'missed_per_1000_scans': round(1000 * pi * (1 - rec), 1)}
        res['by_prevalence'][f'{pi:.0%}'] = rows

        # prior shift, checked by re-weighting: each legit row counts w0 so phishing share becomes pi
        shift = logit(pi) - logit(prior_fit); q = sig(hold.z.values + shift)
        w = np.where(y == 1, 1.0, (1 - pi) / pi * (y == 1).sum() / (y == 0).sum())
        bands = []
        for lo, hi in [(0, .01), (.01, .05), (.05, .2), (.2, .5), (.5, .8), (.8, 1.01)]:
            m = (q >= lo) & (q < hi)
            if m.any():
                bands.append({'band': f'{lo}-{min(hi, 1)}', 'share_of_scans': round(float(w[m].sum() / w.sum()), 4),
                              'predicted': round(float(np.average(q[m], weights=w[m])), 4), 'actual': round(float(np.average(y[m], weights=w[m])), 4)})
        ece = sum(b['share_of_scans'] * abs(b['predicted'] - b['actual']) for b in bands)
        res['prior_shift'][f'{pi:.0%}'] = {'logit_shift': round(float(shift), 3), 'raw_0.5_becomes': round(float(sig(shift)), 4),
                                           'raw_0.9_becomes': round(float(sig(logit(.9) + shift)), 4), 'raw_0.99_becomes': round(float(sig(logit(.99) + shift)), 4),
                                           'ece_reweighted': round(float(ece), 4), 'reliability': bands}

    sub = ROOT / 'data/processed/v6_legit_subdomains.csv'
    if sub.exists():
        s = pd.read_csv(sub); ps = sig(score(s.url.tolist()))
        res['legit_subdomains'] = {'rows': len(s), **{f'false_alarm_rate_at_{t}': round(float((ps >= t).mean()), 4) for t in THRESHOLDS},
                                   'mean_score': round(float(ps.mean()), 3),
                                   'worst_examples': s.assign(p=ps).nlargest(15, 'p')[['host', 'p']].round(3).values.tolist()}
    (ROOT / 'reports/prevalence_v5.json').write_text(json.dumps(res, indent=1))
    for k, rows in res['by_prevalence'].items():
        print(f'π={k}: ' + ' | '.join(f"t={t} prec {r['precision']:.2f}, FA/1000 {r['false_alarms_per_1000_scans']}, caught {r['caught_per_1000_scans']}/{1000 * float(k[:-1]) / 100:.0f}"
                                     for t, r in rows.items()))
    print(json.dumps(res['prior_shift']['3%'], indent=1)); print(json.dumps(res.get('legit_subdomains'), indent=1))


if __name__ == '__main__':
    main()
