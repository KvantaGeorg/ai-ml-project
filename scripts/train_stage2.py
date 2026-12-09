"""Stage 2: a LEARNED second model that replaces the hand-written known-domain rules, plus an ablation.

Rules we had in front of the models: (1) known-domain allowlist (Tranco top 10k + popular .lt), (2) subdomain trust
for known domains unless phishing was seen on their subdomains. They encode real knowledge the hostname models
cannot see (is this site popular? is it a platform where anyone can publish?). Stage 2 gives that knowledge to a
model as FEATURES and lets it learn the weights:
  z            v6 ensemble logit (the address text)
  ranked       the registrable domain is in our popularity table
  pop_bare     popularity (log rank, 0..1) when the host IS the domain (swedbank.lt)
  pop_sub      popularity when the host is a subdomain of it (ib.swedbank.lt, sites.google.com)
  z_x_pop      address score × popularity: lets popularity soften (or not) a strong text signal
  brand_bad    the address imitates a brand (homoglyph, brand name inside another domain, one-letter typo)
  brand_tld    a brand name with another ending (amazon.de): mostly real national sites
  (abused_sub, used until 9 Dec, is only kept for the old configurations in the ablation)
There is deliberately no plain "has a subdomain" feature: PhiUSIIL carries the subdomain = phishing shortcut that
v6 removed, and the address text (z) already sees the subdomain.
Popularity table: Tranco top 100k + .lt domains in the top 300k (what the app can ship).

Leak check (why the training data matters): in our fresh data 100% of legitimate rows come from Tranco and 95% of
phishing does not, so "ranked" alone separates them and fresh metrics would be fake. In PhiUSIIL, ranked shares are
similar (val: legit 33%, phishing 31%; top 100k: phishing 27% vs legit 10%), so popularity has to be combined with
the other features. Stage 2 is therefore fitted on PhiUSIIL val (never used by v6) + fresh_stack + legitimate
subdomains that v6 did not train on. The honest test for popularity is PhiUSIIL test; the fresh holdout is
reported but flagged as optimistic for any popularity-based method (rules included).
Writes model/stage2.json, scn/model/popularity.json, reports/stage2_ablation.json.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import json, math, zipfile
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from evaluate_v3 import load, logits, ece
from src.preprocessing import extract

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / 'data/processed'
GLOBAL_TOP, LT_TOP, CAP = 100_000, 300_000, 300_000
FEATURES = ['z', 'ranked', 'pop_bare', 'pop_sub', 'z_x_pop', 'brand_bad', 'brand_tld']
# abused_sub was dropped on 9 Dec: it fired on 9 fitting rows (none phishing), so its weight was noise
FEATURES_V6 = ['z', 'ranked', 'pop_bare', 'pop_sub', 'abused_sub', 'z_x_pop']  # the stage 2 that went live on 8 Dec, kept for the comparison
sig = lambda x: 1 / (1 + np.exp(-x))


def host_of(u):
    h = str(u).split('://', 1)[-1].split('/', 1)[0].split('?', 1)[0].split('#', 1)[0].split('@')[-1].split(':', 1)[0].lower().rstrip('.')
    return h[4:] if h.startswith('www.') else h


def _js_consts():
    import re
    src = (ROOT / 'scn/infer.js').read_text()
    generic = set(json.loads(re.search(r"const GENERIC = new Set\((\[[^\]]*\])", src).group(1).replace("'", '"')))
    homo = json.loads(re.search(r"const HOMO = (\[\[.*?\]\]);", src).group(1).replace("'", '"'))
    return generic, homo


def osa(a, b):
    if abs(len(a) - len(b)) > 1: return 9
    d = [[i] + [0] * len(b) for i in range(len(a) + 1)]
    for j in range(1, len(b) + 1): d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]: d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[len(a)][len(b)]


def brand_features(host, domain, S, generic, homo):
    """Python twin of brandFeatures() in scn/infer.js: [brand_bad, brand_tld]."""
    import re
    un = lambda t: __import__('functools').reduce(lambda s, ab: s.replace(ab[0], ab[1]), homo, t)
    suffix = '.'.join(domain.split('.')[1:])
    own = host[:-len(suffix) - 1] if suffix and host.endswith('.' + suffix) else '.'.join(host.split('.')[:-1])
    tokens = [t for t in re.split(r'[.-]', own) if len(t) >= 3]; sld = domain.split('.')[0]
    for b, official in S['brands'].items():
        if domain == official: continue
        for t in tokens:
            if t == b and sld == b: return (0, 1)
            if len(b) >= 4 and t != b and un(t) == b: return (1, 0)
            hit = (t == b and any(len(w) >= 4 and w in host for w in S['words'])) if b in generic else (t == b or (len(b) >= 5 and b in t))
            if hit: return (1, 0)
            if b in generic: continue
            if len(b) >= 6 and len(t) >= 5 and osa(t, b) == 1 and (len(t) >= len(b) or t[0] == b[0]): return (1, 0)
    return (0, 0)


def py_public():
    import re
    src = (ROOT / 'scn/infer.js').read_text()
    priv = json.loads(re.search(r"const PRIVATE = (\[[^\]]*\])", src).group(1).replace("'", '"'))
    return [x for x in priv if extract('abc.' + x).top_domain_under_public_suffix != 'abc.' + x]


def js_registrable(h, priv, second):
    for x in priv:
        if h == x or h.endswith('.' + x):
            rest = [p for p in h[:-len(x) - 1].split('.') if p]
            return rest[-1] + '.' + x if rest else h
    q = h.split('.')
    return '.'.join(q[-3:]) if len(q) >= 3 and len(q[-1]) == 2 and q[-2] in second else '.'.join(q[-2:])


def py_private(ranked):
    """PSL private suffixes (dynamic DNS, cloud) that our Python PSL knows but the short JS list does not, where it
    matters: the JS view would land on a ranked domain (kamoguva.home-webserver.de → home-webserver.de)."""
    import re
    src = (ROOT / 'scn/infer.js').read_text()
    priv = set(json.loads(re.search(r"const PRIVATE = (\[[^\]]*\])", src).group(1).replace("'", '"')))
    second = set(json.loads(re.search(r"const SECOND = new Set\((\[[^\]]*\])", src).group(1).replace("'", '"')))
    return sorted(x for x in extract.tlds if '.' in x and not x.startswith('*') and x not in priv
                  and js_registrable('abc.' + x, priv, second) in ranked and extract('abc.' + x).top_domain_under_public_suffix == 'abc.' + x)


def context():
    """Everything stage 2 needs to build its features; shared with analyze_errors.py and train_deepcheck.py."""
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco.zip') as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'domain'])
    tr['domain'] = tr.domain.str.lower()
    keep = tr[(tr['rank'] <= GLOBAL_TOP) | ((tr['rank'] <= LT_TOP) & tr.domain.str.endswith('.lt'))]
    rank = dict(zip(keep.domain, keep['rank']))
    allow = json.load(open(ROOT / 'scn/model/allowlist.json'))
    allow_set = set(allow['domains']) | set(allow['regional']); no_sub = set(allow['no_subdomain_trust'])

    # abuse list from TRAINING phishing only
    phi_train = pd.read_csv(P / 'train.csv'); parts = pd.read_csv(P / 'v5_fresh_parts.csv')
    tr_phish = pd.concat([phi_train[phi_train.label == 1].url, parts[(parts.part == 'fresh_train') & (parts.label == 1)].url])
    abused = set()
    for u in tr_phish:
        h = host_of(u); d = extract(h).top_domain_under_public_suffix
        if d and h != d and d in rank: abused.add(d)

    models = load(); ens = json.load(open(ROOT / 'model/ensemble.json'))
    S = json.load(open(ROOT / 'scn/model/signals.json')); generic, homo = _js_consts()

    def frame(df):
        df = df[['url', 'label']].copy(); df['host'] = df.url.map(host_of)
        df['domain'] = df.host.map(lambda h: extract(h).top_domain_under_public_suffix or h)
        df['z'] = logits(models, df.url.tolist()) @ np.array(ens['coef']) + ens['intercept']
        r = df.domain.map(rank)
        df['ranked'] = r.notna().astype(float); df['pop'] = (1 - np.log10(r.fillna(CAP)) / math.log10(CAP)).clip(0, 1) * df.ranked
        df['sub'] = (df.host != df.domain).astype(float); df['pop_bare'] = df['pop'] * (1 - df['sub']); df['pop_sub'] = df['pop'] * df['sub']
        df['abused_sub'] = df.domain.isin(abused).astype(float) * df['sub']; df['z_x_pop'] = df.z * df['pop']
        ip = df.host.str.fullmatch(r'[\d.]+|\[?[0-9a-f:]+\]?')
        bf = [(0, 0) if i else brand_features(h, d, S, generic, homo) for h, d, i in zip(df.host, df.domain, ip)]
        df['brand_bad'] = [float(a) for a, _ in bf]; df['brand_tld'] = [float(b) for _, b in bf]
        # the rules, for the ablation (same logic as scn/infer.js)
        df['rule_known'] = (df['sub'] == 0) & df.domain.isin(allow_set)
        df['rule_known_sub'] = df.rule_known | ((df['sub'] == 1) & df.domain.isin(allow_set) & ~df.domain.isin(no_sub))
        return df

    return {'tr': tr, 'keep': keep, 'rank': rank, 'abused': abused, 'models': models, 'ens': ens, 'parts': parts, 'frame': frame}


def stage2_proba(F):
    m = json.load(open(ROOT / 'model/stage2.json'))
    return sig(F[m['features']].values @ np.array(m['coef']) + m['intercept'])


def main():
    C = context(); keep, rank, abused, models, ens, parts, frame = (C[k] for k in ['keep', 'rank', 'abused', 'models', 'ens', 'parts', 'frame'])
    subs = pd.read_csv(P / 'v6_legit_subdomains.csv')
    tr_i, te_i = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=6).split(subs, groups=subs.domain))
    sub_train, sub_test = subs.iloc[tr_i], subs.iloc[te_i]
    used_by_v6 = set(sub_train.sample(16000, random_state=6).url)  # same draw as train_v6 --subs 16000
    sub_unused = sub_train[~sub_train.url.isin(used_by_v6)].sample(4000, random_state=2)
    old = pd.read_csv(P / 'val.csv')[['url', 'label']].assign(fresh=0)
    # legitimate sites that are NOT from Tranco (Wikidata official websites): one half is a test set. With --wiki the
    # other half is added to the fit, to teach stage 2 that "not in the popularity table" is normal for a small honest
    # site. That is a CANDIDATE (written to *_wiki.json, live files untouched): see docs/MODEL_CARD.md.
    wiki = pd.read_csv(P / 'wikidata_legit_test.csv'); wiki_fit, wiki_test = wiki.iloc[::2], wiki.iloc[1::2]
    use_wiki = '--wiki' in sys.argv
    new = pd.concat([parts[parts.part == 'fresh_stack'][['url', 'label']], sub_unused[['url', 'label']]] + ([wiki_fit[['url', 'label']]] if use_wiki else [])).assign(fresh=1)
    fit = pd.concat([old, new], ignore_index=True)
    # old (PhiUSIIL) and fresh rows get the same total weight: the fresh data is what users scan today
    w = np.where(fit.fresh == 1, 1.0, (fit.fresh == 1).sum() / (fit.fresh == 0).sum())
    if use_wiki:  # the extra legitimate rows must not change the class balance (it would only move the threshold):
        legit = ((fit.fresh == 1) & (fit.label == 0)).values  # fresh legitimate rows keep their old total weight
        w[legit] *= (legit.sum() - len(wiki_fit)) / legit.sum(); w[fit.fresh.values == 0] = w[fit.fresh.values == 1].sum() / (fit.fresh == 0).sum()
    print('stage 2 fit rows', len(fit), 'phishing share', round(fit.label.mean(), 3), '| abused domains', len(abused), flush=True)
    F = frame(fit)
    lr = LogisticRegression(C=1.0, max_iter=2000).fit(F[FEATURES].values, F.label.values, sample_weight=w)
    lr6 = LogisticRegression(C=1.0, max_iter=2000).fit(F[FEATURES_V6].values, F.label.values, sample_weight=w)
    fit_share = float(np.average(F.label.values, weights=w))
    coef = dict(zip(FEATURES, np.round(lr.coef_[0], 3).tolist()))
    print('weights', coef, 'intercept', round(float(lr.intercept_[0]), 3), flush=True)

    # temporal phishing (as in train_v6)
    from train_v6 import temporal_set
    seen = set(parts.domain) | set(subs.domain)
    sets = {'phiusiil_test (fair for popularity)': pd.read_csv(P / 'test.csv'), 'fresh_holdout (optimistic for popularity)': parts[parts.part == 'holdout'],
            'legit_subdomains_test': sub_test, 'temporal_new_phishing': temporal_set(seen), 'synthetic_unseen_brands': pd.read_csv(P / 'v5_synthetic_test.csv')}
    sets['wikidata_legit (not from Tranco)'] = wiki_test
    res = {'features': FEATURES, 'weights': coef, 'intercept': round(float(lr.intercept_[0]), 3), 'fit_rows': len(fit),
           'fit_phishing_share': fit_share, 'abused_domains': len(abused), 'sets': {}}
    for name, df in sets.items():
        D = frame(df); y = D.label.values; pz = sig(D.z.values); p2 = lr.predict_proba(D[FEATURES].values)[:, 1]
        p6 = lr6.predict_proba(D[FEATURES_V6].values)[:, 1]
        cfg = {'A. models only': pz, 'B. + known-domain rule': np.where(D.rule_known, 0, pz),
               'C. + subdomain trust rule': np.where(D.rule_known_sub, 0, pz), 'D. stage 2 (learned, no rules)': p6,
               'D+. stage 2 + lookalike rule (live until 9 Dec, approx.)': np.where((D.brand_bad == 1) & ~D.rule_known, np.maximum(p6, .99), p6),
               'E. stage 2 + brand features (learned)': p2}
        out = {'rows': len(D)}
        for k, p in cfg.items():
            pred = p >= .5
            if len(set(y)) > 1:
                fpr = float(pred[y == 0].mean())
                out[k] = {'f1': round(f1_score(y, pred), 3), 'recall': round(recall_score(y, pred), 3), 'false_alarms': round(fpr, 4),
                          'auc': round(roc_auc_score(y, p), 3) if k[:2] in ('A.', 'D.', 'E.') else None, 'ece': round(ece(y, p), 3) if k[:2] in ('A.', 'D.', 'E.') else None}
            else:
                out[k] = {('flagged' if y[0] == 0 else 'caught'): round(float(pred.mean()), 3)}
        if name.startswith('wikidata'):
            out['in_popularity_table'] = round(float(D.ranked.mean()), 3)
            out['flagged_if_not_in_table'] = round(float((p2[D.ranked == 0] >= .5).mean()), 3); out['flagged_if_in_table'] = round(float((p2[D.ranked == 1] >= .5).mean()), 3)
            hold = frame(parts[(parts.part == 'holdout') & (parts.label == 1)])  # fair mixed set: 2026 phishing + these sites
            yy = np.r_[np.ones(len(hold)), np.zeros(len(D))]; pp = np.r_[lr.predict_proba(hold[FEATURES].values)[:, 1], p2]; pa = np.r_[sig(hold.z.values), pz]
            out['with_holdout_phishing'] = {'stage2': {'f1': round(f1_score(yy, pp >= .5), 3), 'auc': round(roc_auc_score(yy, pp), 3)},
                                            'models_only': {'f1': round(f1_score(yy, pa >= .5), 3), 'auc': round(roc_auc_score(yy, pa), 3)}}
        if name.startswith('synthetic'):
            ph = y == 1
            out = {'rows': len(D), **{k: {'lookalikes_caught': round(float((p[ph] >= .5).mean()), 3), 'official_flagged': round(float((p[~ph] >= .5).mean()), 3)} for k, p in cfg.items()}}
        if name.startswith('phiusiil'):  # where does stage 2 differ from the rules?
            D['p2'] = p6; D['pc'] = cfg['C. + subdomain trust rule']
            out['phishing_passed_by_rules_caught_by_stage2'] = int(((D.pc < .5) & (D.p2 >= .5) & (D.label == 1)).sum())
            out['examples_caught'] = D[(D.pc < .5) & (D.p2 >= .5) & (D.label == 1)].host.head(10).tolist()
            out['legit_blocked_by_stage2_not_rules'] = int(((D.pc < .5) & (D.p2 >= .5) & (D.label == 0)).sum())
        if name.startswith('fresh_holdout'):  # stage 2 is calibrated on the 50/50 fresh holdout as is (ECE ~0.03), like the ensemble
            va = p2
            res['thresholds'] = {str(t): {'recall': float((va[y == 1] >= t).mean()), 'false_alarms': float((va[y == 0] >= t).mean())} for t in [.15, .3, .5, .7]}
        res['sets'][name] = out
        print(name, json.dumps({k: v for k, v in out.items() if not isinstance(v, list)}), flush=True)

    if use_wiki:
        (ROOT / 'reports/stage2_ablation_wiki.json').write_text(json.dumps(res, indent=1)); return
    json.dump({'features': FEATURES, 'coef': lr.coef_[0].tolist(), 'intercept': float(lr.intercept_[0]), 'cap_rank': CAP,
               'fit_phishing_share': fit_share, 'ensemble_version': ens.get('version'),
               'fitted_on': 'PhiUSIIL val (half the weight) + fresh_stack + 4k legitimate subdomains unused by v6 (other half)'}, open(ROOT / 'model/stage2.json', 'w'), indent=2)
    k = keep.sort_values('rank')  # Tranco ranks 1..GLOBAL_TOP are consecutive: store the order, plus the .lt extras
    pop = {'cap_rank': CAP, 'top': k[k['rank'] <= GLOBAL_TOP].domain.tolist(), 'extra': dict(zip(k[k['rank'] > GLOBAL_TOP].domain, k[k['rank'] > GLOBAL_TOP]['rank'].astype(int))),
           'abused': sorted(abused),
           # suffixes that scn/infer.js treats as private platforms but our Python PSL snapshot does not: the browser
           # uses the Python view for stage 2 so both compute the same features
           'py_public': py_public(), 'py_private': py_private(set(keep.domain))}
    (ROOT / 'scn/model/popularity.json').write_text(json.dumps(pop, separators=(',', ':')))
    (ROOT / 'reports/stage2_ablation.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
