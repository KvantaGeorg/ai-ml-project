"""Promotion gate: a retrained model may replace the live one only if it is NOT WORSE on the fixed test sets.
Protects against bad retraining runs and against poisoned feedback that slipped through curate_feedback.py.

    python scripts/promotion_gate.py              # compare reports/stage2_ablation.json with reports/live_baseline.json
    python scripts/promotion_gate.py --set-baseline   # after a model is promoted: its numbers become the new bar
Exit code 1 if any check fails (scripts/rebuild_all.sh stops before exporting to the site).
"""
from pathlib import Path
import argparse, json, sys

ROOT = Path(__file__).resolve().parents[1]
LIVE = 'E. stage 2 + brand features (learned)'
# (set, metric, direction, allowed slack). Slack covers training noise between runs.
CHECKS = [('fresh_holdout (optimistic for popularity)', 'f1', 'up', .005), ('fresh_holdout (optimistic for popularity)', 'false_alarms', 'down', .005),
          ('fresh_holdout (optimistic for popularity)', 'auc', 'up', .005), ('phiusiil_test (fair for popularity)', 'f1', 'up', .005),
          ('phiusiil_test (fair for popularity)', 'false_alarms', 'down', .005), ('legit_subdomains_test', 'flagged', 'down', .005),
          ('temporal_new_phishing', 'caught', 'up', .01), ('synthetic_unseen_brands', 'lookalikes_caught', 'up', .01),
          ('synthetic_unseen_brands', 'official_flagged', 'down', .01),
          ('wikidata_legit (not from Tranco)', 'flagged', 'down', .005)]


def numbers(path, key=LIVE):
    sets = json.loads(Path(path).read_text())['sets']
    return {f'{s}/{m}': sets[s][key][m] for s, m, _, _ in CHECKS}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--set-baseline', action='store_true')
    ap.add_argument('--candidate', default=str(ROOT / 'reports/stage2_ablation.json')); a = ap.parse_args()
    cand = numbers(a.candidate); base_path = ROOT / 'reports/live_baseline.json'
    if a.set_baseline:
        base_path.write_text(json.dumps(cand, indent=1)); print('baseline saved:', base_path); return
    base = json.loads(base_path.read_text()); fails = []
    for s, m, d, slack in CHECKS:
        k = f'{s}/{m}'; b, c = base[k], cand[k]
        ok = c >= b - slack if d == 'up' else c <= b + slack
        print(f"{'ok  ' if ok else 'FAIL'} {k:60s} live {b:.4f}  new {c:.4f}")
        if not ok: fails.append(k)
    if fails: print(f'\nNOT promoted: worse on {len(fails)} check(s).'); sys.exit(1)
    print('\nPromotion allowed: not worse on any fixed test set.')


if __name__ == '__main__':
    main()
