"""v5 training data: fresh data in training, cleaned Tranco labels, synthetic lookalikes.

Splits (all by registrable domain, so no domain is in two places):
- fresh HOLDOUT half: the same split as v4 (seed 0). Never used for training or any choice. Reported twice:
  as is (comparable with v4), and with the label cleaning below applied.
- fresh CALIB half -> 70% fresh_train (base models learn the 2026 distribution), 30% fresh_stack (epoch choice +
  ensemble/calibration fit).
- PhiUSIIL train (sample) as before.

Label cleaning (rules fixed before looking at any model output): a Tranco "legitimate" row is dropped when it is
(a) a lookalike of a curated brand (homoglyph, one-character typo, brand inside another domain), or
(b) gambling vocabulary. Only homoglyph lookalikes are used here: brand-in-domain and typos also hit real
corporate domains (microsofttranslator.com, alibabagroup.com) and would remove true legitimate rows.
(b') gambling vocabulary (bet/casino/slot/judi/togel/...). Tranco ranks popularity, not safety, so these are noise.

Synthetic data (brands are split 70/30: lookalikes of 30% of brands are kept as a separate test of generalisation):
- phishing: homoglyphs (paypa1), typos (micosoft), brand+word combos (paypal-login-secure.xyz), brand-as-subdomain
  (paypal.com.verify-acc.xyz). Only for the 70% training brands.
- legitimate: official brand domains and common official subdomains (login.microsoft.com), plus Tranco top-10k bare
  domains that appear nowhere in the fresh set.
Writes data/processed/v5_*.csv and reports/v5_data_report.json.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json
import random
import re
import zipfile
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit
from build_signals import BRANDS

ROOT = Path(__file__).resolve().parents[1]
GAMBLING = re.compile(r'casino|slot|poker|judi|togel|gacor|jackpot|bet\d|\dbet|^bet|bet$|sbobet|1xbet|bookmaker|baccarat')
HOMO = {'o': ['0'], 'l': ['1'], 'i': ['1', 'l'], 'e': ['3'], 'a': ['4'], 's': ['5'], 'm': ['rn'], 'w': ['vv'], 'g': ['9'], 'b': ['8'], 't': ['7']}
UNHOMO = [('rn', 'm'), ('vv', 'w'), ('0', 'o'), ('1', 'l'), ('3', 'e'), ('5', 's'), ('4', 'a'), ('7', 't'), ('8', 'b'), ('9', 'g')]
WORDS = ['login', 'secure', 'verify', 'account', 'update', 'support', 'help', 'auth', 'signin', 'wallet', 'billing',
         'confirm', 'service', 'online', 'center', 'id', 'app', 'web', 'portal', 'my', 'team', 'pay', 'refund',
         'delivery', 'track', 'unlock', 'recovery', 'claim', 'bonus', 'official']
TLDS = ['com', 'net', 'xyz', 'top', 'info', 'online', 'site', 'shop', 'live', 'app', 'io', 'co', 'cc', 'me', 'support',
        'help', 'click', 'link', 'vip', 'icu', 'org', 'pro', 'ru', 'cn', 'lt', 'de']
SUBS = ['login', 'accounts', 'account', 'support', 'help', 'my', 'app', 'mail', 'pay', 'id', 'web', 'business', 'developer']


def osa(a, b):
    if abs(len(a) - len(b)) > 1: return 9
    d = [[i] + [0] * len(b) for i in range(len(a) + 1)]
    for j in range(len(b) + 1): d[0][j] = j
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1]))
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]: d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def unhomo(t):
    for a, b in UNHOMO: t = t.replace(a, b)
    return t


# Brands that are also ordinary words: only flagged next to a phishing word or as a homoglyph (theledger.com is a newspaper).
GENERIC = {'apple', 'chase', 'steam', 'kraken', 'wise', 'booking', 'zoom', 'ledger', 'stripe', 'discord', 'blockchain',
           'messenger', 'telegram', 'outlook', 'uber', 'ing', 'seb', 'bolt', 'wolt', 'disney', 'adobe'}


def lookalike(host, domain, known):
    """Mirror of lookalike() in scn/infer.js (without the 'brand with another ending' soft case)."""
    tokens = [t for t in re.split(r'[.-]', '.'.join(host.split('.')[:-1])) if len(t) >= 3]
    sld = domain.split('.')[0]
    for b, official in BRANDS.items():
        if domain == official or (domain in known and b in sld): continue
        for t in tokens:
            if t == b and sld == b: continue
            if len(b) >= 4 and t != b and unhomo(t) == b: return f'homoglyph:{b}'
            if b in GENERIC:
                if t == b and any(w in host for w in WORDS if len(w) >= 4): return f'brand:{b}'
                continue
            if t == b or (len(b) >= 5 and b in t): return f'brand:{b}'
            if len(b) >= 6 and len(t) >= 5 and osa(t, b) == 1 and (len(t) >= len(b) or t[0] == b[0]): return f'typo:{b}'
    return None


def variants(brand, rng):
    out = set()
    for _ in range(40):
        kind = rng.random(); tld = rng.choice(TLDS); w1, w2 = rng.sample(WORDS, 2)
        if kind < .25:  # homoglyph
            idx = [i for i, c in enumerate(brand) if c in HOMO]
            if not idx: continue
            i = rng.choice(idx); core = brand[:i] + rng.choice(HOMO[brand[i]]) + brand[i + 1:]
            out.add(rng.choice([f'{core}.{tld}', f'{core}-{w1}.{tld}', f'{w1}-{core}.{tld}']))
        elif kind < .45 and len(brand) >= 5:  # typo
            i = rng.randrange(len(brand)); op = rng.random()
            core = (brand[:i] + brand[i + 1:] if op < .3 else brand[:i] + brand[i] + brand[i:] if op < .55 else
                    brand[:i] + brand[i + 1] + brand[i] + brand[i + 2:] if op < .8 and i < len(brand) - 1 else
                    brand[:i] + rng.choice('abcdefghijklmnopqrstuvwxyz') + brand[i + 1:])
            if core != brand: out.add(rng.choice([f'{core}.{tld}', f'{core}-{w1}.{tld}']))
        elif kind < .75:  # brand + words
            out.add(rng.choice([f'{brand}-{w1}.{tld}', f'{w1}-{brand}.{tld}', f'{brand}-{w1}-{w2}.{tld}', f'{brand}{w1}.{tld}',
                                f'{w1}.{brand}-{w2}.{tld}']))
        else:  # brand as subdomain of an attacker domain
            junk = ''.join(rng.choice('abcdefghijklmnopqrstuvwxyz0123456789') for _ in range(rng.randint(5, 9)))
            out.add(rng.choice([f'{brand}.com.{w1}-{junk}.{tld}', f'{w1}.{brand}.{junk}.{tld}', f'{brand}-{w1}.{junk}.{tld}',
                                f'www-{brand}-com.{w1}{rng.randint(1, 99)}.{tld}']))
    return out


def main():
    rng = random.Random(5)
    fresh = pd.read_csv(ROOT / 'data/processed/fresh.csv')
    known = set(json.load(open(ROOT / 'scn/model/allowlist.json'))['domains'])
    cal_idx, hold_idx = next(GroupShuffleSplit(1, test_size=.5, random_state=0).split(fresh, groups=fresh.domain))
    fresh['part'] = ''
    fresh.loc[fresh.index[hold_idx], 'part'] = 'holdout'
    cal = fresh.iloc[cal_idx]
    tr_i, st_i = next(GroupShuffleSplit(1, test_size=.3, random_state=1).split(cal, groups=cal.domain))
    fresh.loc[cal.index[tr_i], 'part'] = 'fresh_train'
    fresh.loc[cal.index[st_i], 'part'] = 'fresh_stack'

    def noise(r):
        if r.label != 0: return None
        if GAMBLING.search(r.host): return 'gambling'
        hit = lookalike(r.host, r.domain, known)
        # Only homoglyphs: brand-in-domain and typos also match real corporate domains (microsofttranslator.com).
        return hit if hit and hit.startswith('homoglyph') else None
    fresh['noise'] = fresh.apply(noise, axis=1)
    fresh['clean'] = fresh.noise.isna()

    brands = sorted(BRANDS); rng.shuffle(brands)
    cut = int(len(brands) * .7); train_brands, test_brands = brands[:cut], brands[cut:]
    syn_ph = [(h, 'syn_train') for b in train_brands for h in variants(b, rng)]
    syn_test = [(h, 'syn_test') for b in test_brands for h in variants(b, rng)]
    syn_legit = [BRANDS[b] for b in BRANDS] + [f'{s}.{BRANDS[b]}' for b in BRANDS for s in rng.sample(SUBS, 4)]
    with zipfile.ZipFile(ROOT / 'data/raw/fresh/tranco.zip') as z:
        tr = pd.read_csv(z.open(z.namelist()[0]), header=None, names=['rank', 'domain'], nrows=10_000)
    used = set(fresh.domain) | set(pd.read_csv(ROOT / 'data/processed/test.csv').domain)
    top = [d for d in tr.domain if d not in used and not GAMBLING.search(d) and not lookalike(d, d, known)]
    syn_legit += rng.sample(top, min(5000, len(top)))

    def rows(hosts, label, src):
        return pd.DataFrame({'url': ['https://' + h for h in hosts], 'label': label, 'source': src})
    bad = {h for h, _ in syn_ph + syn_test}
    syn_legit = [h for h in dict.fromkeys(syn_legit) if h not in bad]
    synth = pd.concat([rows([h for h, _ in syn_ph], 1, 'syn_phish'), rows(syn_legit, 0, 'syn_legit')], ignore_index=True)
    syn_test_df = pd.concat([rows([h for h, _ in syn_test], 1, 'syn_test_phish'),
                             rows([BRANDS[b] for b in test_brands] + [f'login.{BRANDS[b]}' for b in test_brands], 0, 'syn_test_legit')], ignore_index=True)

    P = ROOT / 'data/processed'
    fresh.to_csv(P / 'v5_fresh_parts.csv', index=False)
    synth.to_csv(P / 'v5_synthetic.csv', index=False)
    syn_test_df.to_csv(P / 'v5_synthetic_test.csv', index=False)
    rep = {'fresh_parts': fresh.part.value_counts().to_dict(),
           'noise_dropped_legit': fresh.noise.value_counts().groupby(lambda k: k.split(':')[0]).sum().to_dict(),
           'noise_by_part': fresh[~fresh.clean].part.value_counts().to_dict(),
           'noise_examples': fresh[~fresh.clean].host.head(25).tolist(),
           'synthetic': synth.source.value_counts().to_dict(), 'synthetic_test': syn_test_df.source.value_counts().to_dict(),
           'train_brands': len(train_brands), 'test_brands': test_brands,
           'synthetic_examples': rng.sample([h for h, _ in syn_ph], 15)}
    (ROOT / 'reports/v5_data_report.json').write_text(json.dumps(rep, indent=1))
    print(json.dumps(rep, indent=1))


if __name__ == '__main__':
    main()
