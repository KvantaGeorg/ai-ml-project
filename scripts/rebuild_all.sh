#!/usr/bin/env bash
# Rebuild the live SCN model from the saved raw data, in order, with one command:
#     bash scripts/rebuild_all.sh            # from the raw files in data/raw (deterministic seeds)
#     bash scripts/rebuild_all.sh --fresh    # also re-download PhishTank/OpenPhish/Tranco first (results will differ:
#                                           # the feeds change every hour)
# Environment: python 3.12, pip install -r requirements-lock.txt (exact versions), node 22 for the web tests.
# data/ is not in git (licences and size). Without data/raw the pipeline cannot be rebuilt; see docs/MODEL_CARD.md.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
step() { echo; echo "=== $*"; }

if [[ "${1:-}" == "--fresh" ]]; then
  step "download fresh data (PhishTank, OpenPhish, Tranco)"; $PY scripts/fresh_data.py
fi
step "1. PhiUSIIL split (train/val/test by registrable domain)";       $PY scripts/prepare_data.py
step "2. fresh 2026 data: cleaned labels, synthetic lookalikes, splits"; $PY scripts/build_v5_data.py
step "3. legitimate subdomains (hard negatives)";                        $PY scripts/collect_legit_subdomains.py
step "4. allowlist (now only an input to the ablation) and Why-panel statistics"
$PY scripts/build_allowlist.py; $PY scripts/build_signals.py
step "5. base models: CNN, transformer, TF-IDF LR + calibrated ensemble (v6b recipe)"
# reviewed user feedback (scripts/pull_feedback.py -> curate_feedback.py) joins training, one row per site
EXTRA=(); [[ -s data/processed/feedback_accepted.csv ]] && EXTRA=(--extra-phish data/processed/feedback_accepted.csv --extra-oversample 1)
$PY scripts/train_v6.py --subs 16000 --pair --tag v6b --promote ${EXTRA[@]+"${EXTRA[@]}"}
[[ -f data/processed/wikidata_legit_test.csv ]] || $PY scripts/collect_wikidata_legit.py   # safe sites not from Tranco (test)
step "6. learned stage 2 (popularity + brand features) and the rules-vs-learning ablation"; $PY scripts/train_stage2.py
$PY scripts/ablation_parts.py   # which parts earn their place (measurement only)
step "6b. promotion gate: the new model must not be worse than the live one on any fixed test set"
if ! $PY scripts/promotion_gate.py; then
  [[ "${FORCE:-0}" == "1" ]] || { echo "Stopped before export. Restore with: git checkout model/ scn/model/  (or FORCE=1 to override)"; exit 1; }
fi
step "7. deep check: RDAP domain age + TLS facts, learned fusion"
[[ -f data/raw/rdap_cache.json ]] || $PY scripts/collect_rdap.py
[[ -f data/raw/tls_cache.json ]] || $PY scripts/collect_tls.py
$PY scripts/train_deepcheck.py
step "8. reports: prevalence (3% real-life phishing), error analysis + label noise"
$PY scripts/prevalence_metrics.py; $PY scripts/analyze_errors.py
step "9. export to the browser, shrink weights, parity reference"
$PY scripts/export_web.py
$PY scripts/shrink_web_models.py; $PY scripts/stage2_reference.py
step "10. tests (security, QR parser, JS = Python parity, Python core)"
node --test scn/tests/*.test.js
$PY -m pytest -q tests/test_core.py tests/test_server.py
echo; echo "Done. Open scn/index.html via a local server, or push to deploy (Vercel)."
