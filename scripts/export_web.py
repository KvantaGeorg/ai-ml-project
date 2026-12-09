"""Build the static SCN site in scn/: models as JSON, inference runs in the browser.

Usage:
    .venv/bin/python scripts/export_web.py [--public-url https://scn.example.com]
"""
from pathlib import Path
import argparse, csv, json, shutil, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import joblib, torch
from src.cnn import URLCNN
from src.transformer import HostTransformer

OUT = ROOT / 'scn'


def r(x, d=5):
    return round(float(x), d)


def export_cnn():
    m = URLCNN()
    m.load_state_dict(torch.load(ROOT / 'model/cnn.pt', map_location='cpu', weights_only=True))
    sd = {k: v.tolist() for k, v in m.state_dict().items()}
    rnd = lambda t: [rnd(x) for x in t] if isinstance(t, list) else r(t, 6)
    return {k: rnd(v) for k, v in sd.items()}


def export_transformer():
    m = HostTransformer()
    m.load_state_dict(torch.load(ROOT / 'model/transformer.pt', map_location='cpu', weights_only=True))
    rnd = lambda t: [rnd(x) for x in t] if isinstance(t, list) else r(t, 6)
    return {k: rnd(v.tolist()) for k, v in m.state_dict().items()}


def export_baseline():
    pipe = joblib.load(ROOT / 'model/baseline.joblib')
    vec, lr = pipe.named_steps['tfidfvectorizer'], pipe.named_steps['logisticregression']
    coef, idf = lr.coef_[0], vec.idf_
    grams = {g: [r(idf[i]), r(coef[i])] for g, i in vec.vocabulary_.items()}
    return {'ngram': list(vec.ngram_range), 'intercept': r(lr.intercept_[0], 6), 'grams': grams}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--public-url', default='')
    a = ap.parse_args()
    (OUT / 'model').mkdir(parents=True, exist_ok=True)
    (OUT / 'model/cnn.json').write_text(json.dumps(export_cnn(), separators=(',', ':')))
    (OUT / 'model/baseline.json').write_text(json.dumps(export_baseline(), separators=(',', ':'), ensure_ascii=False))
    (OUT / 'model/transformer.json').write_text(json.dumps(export_transformer(), separators=(',', ':')))
    shutil.copy(ROOT / 'model/ensemble.json', OUT / 'model/ensemble.json')
    shutil.copy(ROOT / 'model/stage2.json', OUT / 'model/stage2.json')
    if (ROOT / 'model/deepcheck.json').exists(): shutil.copy(ROOT / 'model/deepcheck.json', OUT / 'model/deepcheck.json')
    evidence = {'metrics': json.loads((ROOT / 'reports/metrics.json').read_text()),
                'v3': json.loads((ROOT / 'reports/metrics_v3.json').read_text()),
                'v4': json.loads((ROOT / 'reports/metrics_v4.json').read_text()),
                'v5': json.loads((ROOT / 'reports/metrics_v5.json').read_text()),
                'v6': json.loads((ROOT / 'reports/metrics_v6.json').read_text()),
                'stage2': json.loads((ROOT / 'reports/stage2_ablation.json').read_text()),
                'parts': json.loads((ROOT / 'reports/ablation_parts.json').read_text())['configs'],
                'deepcheck': json.loads((ROOT / 'reports/deepcheck_metrics.json').read_text()),
                'failures': list(csv.DictReader((ROOT / 'reports/five_failures.csv').open()))}
    (OUT / 'model/evidence.json').write_text(json.dumps(evidence, indent=1))
    for sub in ('vendor', 'fonts'):
        shutil.copytree(ROOT / 'web' / sub, OUT / sub, dirs_exist_ok=True)
    if a.public_url:
        import qrcode
        qrcode.make(a.public_url.rstrip('/') + '/?scan=1').save(OUT / 'phone-qr.png')
        (OUT / 'public-url.txt').write_text(a.public_url.rstrip('/') + '/?scan=1')
    for f in sorted(OUT.rglob('*')):
        if f.is_file():
            print(f'{f.stat().st_size // 1024:6d} KB  {f.relative_to(ROOT)}')


if __name__ == '__main__':
    main()
