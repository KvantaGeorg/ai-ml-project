"""Compare CNN, transformer, logistic regression and a calibrated ensemble.

- Calibration + ensemble: a logistic regression (stacking) fitted on VALIDATION logits of the three models.
  Its output is a calibrated probability, so 0.9 should mean ~90% of such hosts are phishing (on this data).
- Evaluated on the PhiUSIIL test split (reused, exploratory) and on the FRESH set (PhishTank/OpenPhish + Tranco,
  built today, domains never seen, never used for any choice).
- Writes model/ensemble.json, reports/metrics_v3.json, reports/calibration.png
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score, accuracy_score, roc_auc_score, brier_score_loss, confusion_matrix
from src.cnn import URLCNN
from src.transformer import HostTransformer, encode_hosts
from src.preprocessing import encode_urls, model_texts

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['CNN', 'Transformer', 'Logistic regression']


def load():
    cnn = URLCNN(); cnn.load_state_dict(torch.load(ROOT / 'model/cnn.pt', map_location='cpu', weights_only=True)); cnn.eval()
    tf = HostTransformer(); tf.load_state_dict(torch.load(ROOT / 'model/transformer.pt', map_location='cpu', weights_only=True)); tf.eval()
    return cnn, tf, joblib.load(ROOT / 'model/baseline.joblib')


def logits(models, urls):
    cnn, tf, lr = models
    with torch.inference_mode():
        a = torch.cat([cnn(b) for b in torch.from_numpy(encode_urls(urls)).split(1024)]).numpy()
        b = torch.cat([tf(b) for b in torch.from_numpy(encode_hosts(model_texts(urls))).split(1024)]).numpy()
    c = lr.decision_function(urls)
    return np.stack([a, b, c], 1)


def ece(y, p, bins=10):
    edges = np.linspace(0, 1, bins + 1); idx = np.clip(np.digitize(p, edges) - 1, 0, bins - 1); total = 0
    for k in range(bins):
        m = idx == k
        if m.any(): total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def metrics(y, p):
    pred = p >= .5; tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {'f1': f1_score(y, pred), 'precision': precision_score(y, pred, zero_division=0), 'recall': recall_score(y, pred),
            'accuracy': accuracy_score(y, pred), 'false_positive_rate': float(fp / max(fp + tn, 1)),
            'roc_auc': roc_auc_score(y, p), 'brier': brier_score_loss(y, p), 'ece': ece(y, p)}


def main():
    models = load()
    sets = {k: pd.read_csv(ROOT / f'data/processed/{k}.csv') for k in ['val', 'test', 'fresh']}
    L = {k: logits(models, v.url.tolist()) for k, v in sets.items()}
    stack = LogisticRegression(C=1.0).fit(L['val'], sets['val'].label)
    json.dump({'features': NAMES, 'coef': stack.coef_[0].tolist(), 'intercept': float(stack.intercept_[0]),
               'fitted_on': 'validation split logits (CNN raw logit, transformer raw logit, LR decision function)'},
              open(ROOT / 'model/ensemble.json', 'w'), indent=2)
    out = {'note': 'threshold 0.5 everywhere; ensemble = logistic stacking fitted on validation only',
           'ensemble_weights': dict(zip(NAMES, stack.coef_[0].round(3).tolist())), 'sets': {}}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
    for ax, key in zip(axes, ['test', 'fresh']):
        df, y = sets[key], sets[key].label.values
        probs = {n: 1 / (1 + np.exp(-L[key][:, i])) for i, n in enumerate(NAMES)}
        probs['Ensemble (calibrated)'] = stack.predict_proba(L[key])[:, 1]
        res = {'rows': len(df), 'phishing_fraction': float(y.mean()), 'models': {n: metrics(y, p) for n, p in probs.items()}}
        if key == 'fresh':
            bare = (df.host == df.domain).values
            res['slice_bare_domains_only'] = {'rows': int(bare.sum()), 'why': 'removes the subdomain shortcut: every legit row is a bare domain',
                                              'models': {n: metrics(y[bare], p[bare]) for n, p in probs.items()}}
            res['by_source'] = {s: {'rows': int((df.source == s).sum()), 'ensemble_flag_rate': float((probs['Ensemble (calibrated)'][(df.source == s).values] >= .5).mean())}
                                for s in sorted(df.source.unique())}
            pd.DataFrame({'url': df.url, 'label': y, 'source': df.source, **{n: p for n, p in probs.items()}}).to_csv(ROOT / 'reports/fresh_predictions.csv', index=False)
        out['sets'][key] = res
        for n, p in probs.items():
            edges = np.linspace(0, 1, 11); idx = np.clip(np.digitize(p, edges) - 1, 0, 9)
            xs = [p[idx == k].mean() for k in range(10) if (idx == k).sum() > 20]
            ys = [y[idx == k].mean() for k in range(10) if (idx == k).sum() > 20]
            ax.plot(xs, ys, marker='o', ms=3, label=f"{n} (ECE {res['models'][n]['ece']:.3f})")
        ax.plot([0, 1], [0, 1], 'k--', lw=.8); ax.set(title=f'Calibration: {key} set', xlabel='predicted probability', ylabel='observed phishing fraction')
        ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(ROOT / 'reports/calibration.png', dpi=150)
    (ROOT / 'reports/metrics_v3.json').write_text(json.dumps(out, indent=2))
    for key, res in out['sets'].items():
        print(f"\n== {key} ({res['rows']} rows)")
        for n, m in res['models'].items():
            print(f"{n:24s} F1 {m['f1']:.3f}  P {m['precision']:.3f}  R {m['recall']:.3f}  AUC {m['roc_auc']:.3f}  FPR {m['false_positive_rate']:.3f}  ECE {m['ece']:.3f}")
        if 'slice_bare_domains_only' in res:
            print('-- bare domains only:', res['slice_bare_domains_only']['rows'])
            for n, m in res['slice_bare_domains_only']['models'].items():
                print(f"{n:24s} F1 {m['f1']:.3f}  AUC {m['roc_auc']:.3f}  R {m['recall']:.3f}")
            print(json.dumps(res['by_source']))
    print('\nweights', out['ensemble_weights'])


if __name__ == '__main__':
    main()
