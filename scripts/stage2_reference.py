"""Reference predictions of the full live pipeline (ensemble + stage 2 incl. brand features) for the JS parity test.
Sample: fresh holdout, PhiUSIIL test, legitimate subdomains and synthetic lookalikes (brand cases).
Writes tests/parity_reference.csv (committed; checked in CI by scripts/check_web_parity.js)."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
from train_stage2 import context, stage2_proba, P, ROOT, sig


def main():
    C = context(); parts = C['parts']
    df = pd.concat([parts[parts.part == 'holdout'].sample(400, random_state=1)[['url', 'label']],
                    pd.read_csv(P / 'test.csv').sample(300, random_state=1)[['url', 'label']],
                    pd.read_csv(P / 'v6_legit_subdomains.csv').sample(150, random_state=1)[['url', 'label']],
                    pd.read_csv(P / 'v5_synthetic_test.csv').sample(250, random_state=1)[['url', 'label']]], ignore_index=True)
    F = C['frame'](df)
    out = pd.DataFrame({'url': F.url, 'Ensemble (calibrated)': sig(F.z.values), 'stage2': stage2_proba(F), 'brand_bad': F.brand_bad, 'brand_tld': F.brand_tld})
    (ROOT / 'tests').mkdir(exist_ok=True); out.to_csv(ROOT / 'tests/parity_reference.csv', index=False)
    print(len(out), 'rows; brand_bad', int(out.brand_bad.sum()), 'brand_tld', int(out.brand_tld.sum()))


if __name__ == '__main__':
    main()
