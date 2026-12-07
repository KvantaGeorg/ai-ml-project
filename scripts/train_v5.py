"""v5: retrain CNN, transformer and logistic regression with fresh 2026 data and synthetic lookalikes.

Training rows: PhiUSIIL train sample + fresh_train (cleaned, oversampled) + synthetic (data/processed/v5_*.csv).
Epoch choice and the ensemble/calibration: fresh_stack only. Evaluation, once: fresh holdout (as is and cleaned),
PhiUSIIL test, synthetic lookalikes of brands never used in training. Same architectures and hyperparameters as v3.
Writes model/v5/*, reports/metrics_v5.json. Does not touch the deployed models; promote with --promote.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json, random, shutil, time
import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from src.cnn import URLCNN
from src.transformer import HostTransformer, encode_hosts
from src.preprocessing import encode_urls, model_texts
from evaluate_v3 import metrics

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'model/v5'
NAMES = ['CNN', 'Transformer', 'Logistic regression']
sig = lambda z: 1 / (1 + np.exp(-z))


def train_net(make, encode, x_urls, y, val_urls, val_y, epochs, lr, path, sched=False):
    torch.manual_seed(42)
    x = torch.from_numpy(encode(x_urls)); yt = torch.tensor(y, dtype=torch.float32); vx = torch.from_numpy(encode(val_urls))
    loader = DataLoader(TensorDataset(x, yt), batch_size=256, shuffle=True)
    model = make(); opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * len(loader), pct_start=.1) if sched else None
    loss_fn = torch.nn.BCEWithLogitsLoss(); best, hist, t0 = 1e9, [], time.time()
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            if sch: sch.step()
        model.eval()
        with torch.no_grad(): z = torch.cat([model(b) for b in vx.split(1024)]).numpy()
        ll = log_loss(val_y, np.clip(sig(z), 1e-6, 1 - 1e-6)); hist.append({'epoch': ep + 1, 'stack_log_loss': ll, 'seconds': time.time() - t0})
        print(path.name, hist[-1], flush=True)
        if ll < best: best = ll; torch.save(model.state_dict(), path)
    model.load_state_dict(torch.load(path, weights_only=True)); model.eval()
    return model, hist


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--phiusiil', type=int, default=60000); ap.add_argument('--oversample', type=int, default=3)
    ap.add_argument('--promote', action='store_true'); a = ap.parse_args()
    random.seed(42); np.random.seed(42); torch.set_num_threads(8); OUT.mkdir(exist_ok=True)
    P = ROOT / 'data/processed'
    phi = pd.read_csv(P / 'train.csv')
    phi, _ = train_test_split(phi, train_size=a.phiusiil, stratify=phi.label, random_state=42)
    parts = pd.read_csv(P / 'v5_fresh_parts.csv'); synth = pd.read_csv(P / 'v5_synthetic.csv')
    ftrain = parts[(parts.part == 'fresh_train') & parts.clean]
    stack = parts[parts.part == 'fresh_stack']
    train = pd.concat([phi[['url', 'label']]] + [ftrain[['url', 'label']]] * a.oversample + [synth[['url', 'label']]], ignore_index=True)
    train = train.sample(frac=1, random_state=42)
    urls, y = train.url.tolist(), train.label.values
    print('training rows', len(train), 'phishing share', y.mean().round(3), flush=True)

    t0 = time.time()
    cnn, hc = train_net(URLCNN, encode_urls, urls, y, stack.url.tolist(), stack.label.values, 5, 1e-3, OUT / 'cnn.pt')
    tf, ht = train_net(HostTransformer, lambda u: encode_hosts(model_texts(u)), urls, y, stack.url.tolist(), stack.label.values, 8, 2e-3, OUT / 'transformer.pt', sched=True)
    lr = make_pipeline(FunctionTransformer(model_texts), TfidfVectorizer(analyzer='char', ngram_range=(3, 5), max_features=60000, sublinear_tf=True, lowercase=False),
                       LogisticRegression(max_iter=300, C=2, solver='liblinear', random_state=42)).fit(urls, y)
    joblib.dump(lr, OUT / 'baseline.joblib', compress=3)
    train_seconds = time.time() - t0

    def logits(u):
        with torch.inference_mode():
            c = torch.cat([cnn(b) for b in torch.from_numpy(encode_urls(u)).split(1024)]).numpy()
            t = torch.cat([tf(b) for b in torch.from_numpy(encode_hosts(model_texts(u))).split(1024)]).numpy()
        return np.stack([c, t, lr.decision_function(u)], 1)

    Ls = logits(stack.url.tolist())
    ens = LogisticRegression(C=1.0).fit(Ls, stack.label.values)
    coef, intercept = ens.coef_[0].tolist(), float(ens.intercept_[0])
    json.dump({'version': 'v5', 'features': NAMES, 'coef': coef, 'intercept': intercept,
               'fitted_on': 'fresh_stack (30% of the fresh calib half, split by domain)'}, open(OUT / 'ensemble.json', 'w'), indent=2)

    hold = parts[parts.part == 'holdout']; test = pd.read_csv(P / 'test.csv'); syn = pd.read_csv(P / 'v5_synthetic_test.csv')
    v4 = json.load(open(ROOT / 'model/ensemble.json'))
    sets = {'fresh_holdout': hold, 'fresh_holdout_cleaned': hold[hold.clean], 'phiusiil_test': test, 'synthetic_unseen_brands': syn}
    res = {'version': 'v5', 'training_rows': len(train), 'train_seconds': round(train_seconds), 'weights': dict(zip(NAMES, np.round(coef, 3).tolist())),
           'history': {'cnn': hc, 'transformer': ht}, 'sets': {}}
    from evaluate_v3 import load, logits as old_logits
    old = load()
    for name, df in sets.items():
        yv = df.label.values; L5 = logits(df.url.tolist()); L4 = old_logits(old, df.url.tolist())
        p5 = ens.predict_proba(L5)[:, 1]; p4 = sig(L4 @ np.array(v4['coef']) + v4['intercept'])
        r = {'rows': len(df), 'v4_ensemble': metrics(yv, p4) if len(set(yv)) > 1 else None, 'v5_ensemble': metrics(yv, p5) if len(set(yv)) > 1 else None,
             **{f'v5_{n}': metrics(yv, sig(L5[:, i])) for i, n in enumerate(NAMES) if len(set(yv)) > 1}}
        if name == 'synthetic_unseen_brands':
            ph = yv == 1
            r = {'rows': len(df), 'recall_phish_v4': float((p4[ph] >= .5).mean()), 'recall_phish_v5': float((p5[ph] >= .5).mean()),
                 'false_alarm_official_v4': float((p4[~ph] >= .5).mean()), 'false_alarm_official_v5': float((p5[~ph] >= .5).mean())}
        res['sets'][name] = r
        if name == 'fresh_holdout':
            for lo, hi in [(0, .05), (.05, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)]:
                m = (p5 >= lo) & (p5 < hi); res.setdefault('holdout_reliability_v5', []).append(
                    {'band': f'{lo}-{min(hi, 1)}', 'share': round(float(m.mean()), 3), 'predicted': round(float(p5[m].mean()), 3) if m.any() else None,
                     'actual': round(float(yv[m].mean()), 3) if m.any() else None})
            res['thresholds_v5'] = {str(t): {'recall': float((p5[yv == 1] >= t).mean()), 'false_alarms': float((p5[yv == 0] >= t).mean())} for t in [.15, .3, .5, .7]}
    (ROOT / 'reports/metrics_v5.json').write_text(json.dumps(res, indent=2))
    for name, r in res['sets'].items():
        if 'v5_ensemble' in r and r['v5_ensemble']:
            o, n = r['v4_ensemble'], r['v5_ensemble']
            print(f"{name:26s} v4 F1 {o['f1']:.3f} AUC {o['roc_auc']:.3f} FPR {o['false_positive_rate']:.3f} ECE {o['ece']:.3f} | "
                  f"v5 F1 {n['f1']:.3f} AUC {n['roc_auc']:.3f} FPR {n['false_positive_rate']:.3f} ECE {n['ece']:.3f}")
        else: print(name, r)
    print('weights', res['weights'], 'thresholds', json.dumps(res['thresholds_v5']))
    if a.promote:
        for f in ['cnn.pt', 'transformer.pt', 'baseline.joblib', 'ensemble.json']: shutil.copy(OUT / f, ROOT / 'model' / f)
        print('promoted v5 into model/')


if __name__ == '__main__':
    main()
