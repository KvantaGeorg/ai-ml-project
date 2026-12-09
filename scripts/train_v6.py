"""v6-data: v5 training data + 40k legitimate subdomains (hard negatives). Same architectures and hyperparameters.

Why: v5 flags 66% of real subdomains (api., login., moodle.) as phishing: in its data a subdomain almost always meant
phishing. Subdomains are split BY REGISTRABLE DOMAIN: 80% training, 20% test (never seen, measures the fix).
Epoch choice and the ensemble: fresh_stack only, unchanged from v5, so the probability means the same thing and the
app's prior shift (fitted share 0.51) still holds. Evaluation once on:
- fresh holdout (the v5 benchmark), PhiUSIIL test, synthetic lookalikes of unseen brands;
- legit_subdomains_test (false alarms on new real subdomains);
- temporal: phishing first submitted to PhishTank/OpenPhish AFTER the fresh download (7 Dec 00:11 local) on domains
  that appear nowhere in training or the holdout: "tomorrow's phishing", recall only.
Writes model/v6/*, reports/metrics_v6.json. Does not touch the deployed models; promote with --promote.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import argparse, glob, json, random, shutil, time
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer
from src.cnn import URLCNN
from src.transformer import HostTransformer, encode_hosts
from src.preprocessing import encode_urls, model_texts, extract
from evaluate_v3 import metrics, load, logits as old_logits
from train_v5 import train_net, NAMES, sig

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'model/v6'
P = ROOT / 'data/processed'
FRESH_DOWNLOAD = pd.Timestamp('2026-12-06T22:11:00Z')
dom = lambda h: extract(h).top_domain_under_public_suffix or h


def temporal_set(known_domains):
    rows = []
    for f in sorted(glob.glob(str(ROOT / 'data/raw/snapshots/*/phishtank.csv'))):
        d = pd.read_csv(f); d = d[pd.to_datetime(d.submission_time, utc=True) > FRESH_DOWNLOAD]; rows += d.url.tolist()
    fresh_oph = set(open(ROOT / 'data/raw/fresh/openphish.txt').read().split())
    for f in sorted(glob.glob(str(ROOT / 'data/raw/snapshots/*/openphish.txt'))):
        rows += [u for u in open(f).read().split() if u not in fresh_oph]
    t = pd.DataFrame({'url': [u for u in rows if '://' in u]}).drop_duplicates()
    t['domain'] = t.url.map(lambda u: dom(u.split('/')[2].split(':')[0].lower()))
    t = t[~t.domain.isin(known_domains)].drop_duplicates('domain')  # one link per domain, nothing seen before
    t['label'] = 1
    return t


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--phiusiil', type=int, default=60000); ap.add_argument('--oversample', type=int, default=3)
    ap.add_argument('--subs', type=int, default=0, help='max subdomains in training (0 = all)')
    ap.add_argument('--pair', action='store_true', help='also add the bare main domain of each training subdomain as legitimate')
    ap.add_argument('--extra-phish', default='', help='labelled csv (url,label,domain) added to training: v7 feed snapshot, or reviewed user feedback')
    ap.add_argument('--extra-oversample', type=int, default=2)
    ap.add_argument('--tag', default='v6'); ap.add_argument('--promote', action='store_true'); a = ap.parse_args()
    global OUT; OUT = ROOT / 'model' / a.tag
    random.seed(42); np.random.seed(42); torch.set_num_threads(8); OUT.mkdir(exist_ok=True)
    phi = pd.read_csv(P / 'train.csv')
    phi, _ = train_test_split(phi, train_size=a.phiusiil, stratify=phi.label, random_state=42)
    parts = pd.read_csv(P / 'v5_fresh_parts.csv'); synth = pd.read_csv(P / 'v5_synthetic.csv')
    ftrain = parts[(parts.part == 'fresh_train') & parts.clean]; stack = parts[parts.part == 'fresh_stack']
    subs = pd.read_csv(P / 'v6_legit_subdomains.csv')
    tr_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=6).split(subs, groups=subs.domain))
    sub_train, sub_test = subs.iloc[tr_i], subs.iloc[te_i]
    if a.subs: sub_train = sub_train.sample(min(a.subs, len(sub_train)), random_state=6)
    if a.pair:  # so that "has a subdomain" alone carries no signal among legitimate sites
        bare = pd.DataFrame({'url': 'https://' + sub_train.domain.drop_duplicates(), 'label': 0})
        sub_train = pd.concat([sub_train[['url', 'label']], bare], ignore_index=True)
    extra = pd.read_csv(a.extra_phish)[['url', 'label', 'domain']] if a.extra_phish else pd.DataFrame(columns=['url', 'label', 'domain'])
    train = pd.concat([phi[['url', 'label']]] + [ftrain[['url', 'label']]] * a.oversample + [synth[['url', 'label']], sub_train[['url', 'label']]]
                      + [extra[['url', 'label']]] * a.extra_oversample, ignore_index=True)
    train = train.sample(frac=1, random_state=42)
    urls, y = train.url.tolist(), train.label.values
    print('training rows', len(train), 'phishing share', y.mean().round(3), '| subdomains train/test', len(sub_train), len(sub_test), flush=True)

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

    ens = LogisticRegression(C=1.0).fit(logits(stack.url.tolist()), stack.label.values)
    coef, intercept = ens.coef_[0].tolist(), float(ens.intercept_[0])
    json.dump({'version': 'v6', 'features': NAMES, 'coef': coef, 'intercept': intercept,
               'fitted_on': 'fresh_stack (30% of the fresh calib half, split by domain)', 'fit_phishing_share': float(stack.label.mean())},
              open(OUT / 'ensemble.json', 'w'), indent=2)

    hold = parts[parts.part == 'holdout']; test = pd.read_csv(P / 'test.csv'); syn = pd.read_csv(P / 'v5_synthetic_test.csv')
    seen = set(parts.domain) | set(subs.domain) | set(extra.domain) | set(phi.url.map(lambda u: dom(u.split('/')[2].split(':')[0].lower()) if '://' in u else dom(u)))
    temporal = temporal_set(seen)
    v5 = json.load(open(ROOT / 'model/ensemble.json')); old = load()
    sets = {'fresh_holdout': hold, 'phiusiil_test': test, 'synthetic_unseen_brands': syn, 'legit_subdomains_test': sub_test, 'temporal_new_phishing': temporal}
    res = {'version': a.tag, 'subs': a.subs, 'pair': a.pair, 'training_rows': len(train), 'train_seconds': round(train_seconds), 'weights': dict(zip(NAMES, np.round(coef, 3).tolist())),
           'history': {'cnn': hc, 'transformer': ht}, 'sets': {}}
    for name, df in sets.items():
        yv = df.label.values; L6 = logits(df.url.tolist()); L5 = old_logits(old, df.url.tolist())
        p6 = ens.predict_proba(L6)[:, 1]; p5 = sig(L5 @ np.array(v5['coef']) + v5['intercept'])
        if len(set(yv)) > 1:
            r = {'rows': len(df), 'v5_ensemble': metrics(yv, p5), 'v6_ensemble': metrics(yv, p6),
                 **{f'v6_{n}': metrics(yv, sig(L6[:, i])) for i, n in enumerate(NAMES)}}
        else:  # one class only: share flagged at each threshold
            r = {'rows': len(df), 'label': int(yv[0]), **{f'{v}_flagged_at_{t}': float((p >= t).mean()) for v, p in [('v5', p5), ('v6', p6)] for t in [.3, .5, .7]},
                 'v5_mean': float(p5.mean()), 'v6_mean': float(p6.mean())}
        if name == 'synthetic_unseen_brands':
            ph = yv == 1
            r = {'rows': len(df), 'recall_phish_v5': float((p5[ph] >= .5).mean()), 'recall_phish_v6': float((p6[ph] >= .5).mean()),
                 'false_alarm_official_v5': float((p5[~ph] >= .5).mean()), 'false_alarm_official_v6': float((p6[~ph] >= .5).mean())}
        if name == 'fresh_holdout':
            res['thresholds_v6'] = {str(t): {'recall': float((p6[yv == 1] >= t).mean()), 'false_alarms': float((p6[yv == 0] >= t).mean())} for t in [.15, .3, .5, .7]}
            res['holdout_reliability_v6'] = [{'band': f'{lo}-{min(hi, 1)}', 'share': round(float(m.mean()), 3), 'predicted': round(float(p6[m].mean()), 3),
                                              'actual': round(float(yv[m].mean()), 3)} for lo, hi in [(0, .05), (.05, .2), (.2, .4), (.4, .6), (.6, .8), (.8, .95), (.95, 1.01)]
                                             for m in [(p6 >= lo) & (p6 < hi)] if m.any()]
        if name == 'legit_subdomains_test':
            r['worst_v6'] = df.assign(p=p6).nlargest(12, 'p')[['host', 'p']].round(3).values.tolist()
        if name == 'temporal_new_phishing':
            r['missed_examples_v6'] = df.assign(p=p6).nsmallest(12, 'p')[['url', 'p']].round(3).values.tolist()
        res['sets'][name] = r
    (ROOT / f'reports/metrics_{a.tag}.json').write_text(json.dumps(res, indent=2))
    for name, r in res['sets'].items():
        if 'v6_ensemble' in r:
            o, n = r['v5_ensemble'], r['v6_ensemble']
            print(f"{name:24s} v5 F1 {o['f1']:.3f} AUC {o['roc_auc']:.3f} FPR {o['false_positive_rate']:.3f} rec {o['recall']:.3f} ECE {o['ece']:.3f} | "
                  f"v6 F1 {n['f1']:.3f} AUC {n['roc_auc']:.3f} FPR {n['false_positive_rate']:.3f} rec {n['recall']:.3f} ECE {n['ece']:.3f}")
        else: print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if not isinstance(v, list)})
    print('weights', res['weights'])
    if a.promote:
        for f in ['cnn.pt', 'transformer.pt', 'baseline.joblib', 'ensemble.json']: shutil.copy(OUT / f, ROOT / 'model' / f)
        print('promoted v6 into model/')


if __name__ == '__main__':
    main()
