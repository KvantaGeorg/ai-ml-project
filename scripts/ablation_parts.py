"""Which parts of the model earn their place? Measurement only: nothing here changes the live model.

1. "Is it just a popularity list?"  Stage 2 without the address models (popularity + brand features only).
2. "Do you need three models?"      The whole pipeline rebuilt with each subset of the base models: the stack is refitted
                                    on fresh_stack and stage 2 on its usual data, exactly as for the live model.
3. Why two stage-2 weights are negative (brand_tld, abused_sub): how often the feature fires and the phishing share there.
Writes reports/ablation_parts.json.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1])); sys.path.insert(0, str(Path(__file__).resolve().parent))
import json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from evaluate_v3 import logits
from train_stage2 import context, FEATURES, ROOT, P, sig
from train_v6 import temporal_set

NAMES = ['CNN', 'Transformer', 'Logistic regression']
CTX = [f for f in FEATURES if f not in ('z', 'z_x_pop')]


def main():
    C = context(); parts, frame, models = C['parts'], C['frame'], C['models']
    subs = pd.read_csv(P / 'v6_legit_subdomains.csv')
    tr_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=6).split(subs, groups=subs.domain))
    sub_train, sub_test = subs.iloc[tr_i], subs.iloc[te_i]
    used = set(sub_train.sample(16000, random_state=6).url); sub_unused = sub_train[~sub_train.url.isin(used)].sample(4000, random_state=2)
    stack = parts[parts.part == 'fresh_stack'][['url', 'label']]
    old = pd.read_csv(P / 'val.csv')[['url', 'label']].assign(fresh=0)
    fit = pd.concat([old, pd.concat([stack, sub_unused[['url', 'label']]]).assign(fresh=1)], ignore_index=True)
    w = np.where(fit.fresh == 1, 1.0, (fit.fresh == 1).sum() / (fit.fresh == 0).sum())
    sets = {'phiusiil_test': pd.read_csv(P / 'test.csv'), 'fresh_holdout': parts[parts.part == 'holdout'], 'legit_subdomains_test': sub_test,
            'temporal_new_phishing': temporal_set(set(parts.domain) | set(subs.domain)), 'synthetic_unseen_brands': pd.read_csv(P / 'v5_synthetic_test.csv'),
            'wikidata_legit': pd.read_csv(P / 'wikidata_legit_test.csv').iloc[1::2]}
    with_logits = lambda df: (lambda F: (F, logits(models, F.url.tolist())))(frame(df))
    Ffit, Lfit = with_logits(fit); Lstack = logits(models, stack.url.tolist()); data = {k: with_logits(v) for k, v in sets.items()}

    def run(cols):
        """cols = indexes of the base models used; [] = no address model at all."""
        def X(F, L):
            if not cols: return F[CTX].values
            z = L[:, cols] @ st.coef_[0] + st.intercept_[0]
            return np.column_stack([z, F[CTX].values, z * F['pop'].values])
        if cols: st = LogisticRegression(C=1.0, max_iter=2000).fit(Lstack[:, cols], stack.label.values)
        m = LogisticRegression(C=1.0, max_iter=2000).fit(X(Ffit, Lfit), Ffit.label.values, sample_weight=w); out = {}
        for k, (F, L) in data.items():
            y = F.label.values; p = m.predict_proba(X(F, L))[:, 1]; pred = p >= .5
            if k.startswith('synthetic'): out[k] = {'lookalikes_caught': round(float(pred[y == 1].mean()), 3)}
            elif len(set(y)) > 1: out[k] = {'f1': round(f1_score(y, pred), 3), 'auc': round(roc_auc_score(y, p), 3), 'false_alarms': round(float(pred[y == 0].mean()), 3)}
            else: out[k] = {('flagged' if y[0] == 0 else 'caught'): round(float(pred.mean()), 3)}
        return out

    cfg = {'no address model (popularity + brand only)': [], 'all three (live recipe)': [0, 1, 2], 'without Transformer': [0, 2], 'without CNN': [1, 2],
           'without logistic regression': [0, 1], 'CNN only': [0], 'Transformer only': [1], 'logistic regression only': [2]}
    res = {'configs': {k: run(v) for k, v in cfg.items()}, 'signs': {}}
    for f in ['brand_bad', 'brand_tld']:
        on = Ffit[f] == 1
        res['signs'][f] = {'rows_in_fit': int(on.sum()), 'phishing_share': round(float(Ffit.label[on].mean()), 3) if on.any() else None,
                           'mean_address_score': round(float(sig(Ffit.z[on]).mean()), 3) if on.any() else None,
                           **{k: int((F[f] == 1).sum()) for k, (F, _) in data.items()}}
    (ROOT / 'reports/ablation_parts.json').write_text(json.dumps(res, indent=1))
    for k, v in res['configs'].items(): print(k, json.dumps(v))
    print(json.dumps(res['signs'], indent=1))


if __name__ == '__main__':
    main()
