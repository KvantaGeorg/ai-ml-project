"""Statistics for the "Why" panel in SCN (human-readable signals next to the model score).

The panel does NOT change the score. It explains a host in plain terms, and each signal carries numbers from the
training data: how often it appears in phishing hosts vs legitimate hosts (PhiUSIIL train split).

Signals: top-level domain, risky words, hyphens, digits, length, subdomain depth, punycode, hosting platforms.
Lookalike detection (brand list below) runs in the browser: homoglyphs (0→o, 1→l, rn→m, vv→w), one-character
typos, and a brand name inside someone else's domain.

Writes scn/model/signals.json and reports/signals_report.json.
"""
from pathlib import Path
import json
import re
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
WORDS = ['login', 'signin', 'secure', 'verify', 'account', 'update', 'support', 'wallet', 'bank', 'confirm', 'auth',
         'recover', 'billing', 'payment', 'service', 'help', 'webmail', 'client', 'unlock', 'validate', 'bonus', 'gift',
         'prize', 'claim', 'reward', 'delivery', 'parcel', 'track', 'invoice', 'refund', 'alert', 'access', 'online']
PLATFORMS = ['github.io', 'vercel.app', 'netlify.app', 'herokuapp.com', 'blogspot.com', 'web.app', 'firebaseapp.com',
             'pages.dev', 'workers.dev', 'azurewebsites.net', 'cloudfront.net', 'appspot.com', 'wixsite.com', 'weebly.com',
             '000webhostapp.com', 'glitch.me', 'repl.co', 'onrender.com', 'ngrok.io', 'ngrok-free.app', 'sharepoint.com',
             'godaddysites.com', 'webflow.io', 'r2.dev', 'b-cdn.net', 'ipfs.io', 'square.site', 'framer.app']
# Most-imitated brands -> official registrable domain. Lookalikes are only checked against this curated list,
# because generic words from a top-sites list ("store", "cloud") would produce false "brand" claims.
BRANDS = {
    'paypal': 'paypal.com', 'apple': 'apple.com', 'icloud': 'icloud.com', 'microsoft': 'microsoft.com',
    'office365': 'office.com', 'outlook': 'outlook.com', 'hotmail': 'hotmail.com', 'onedrive': 'live.com',
    'sharepoint': 'sharepoint.com', 'google': 'google.com', 'gmail': 'gmail.com', 'youtube': 'youtube.com',
    'facebook': 'facebook.com', 'instagram': 'instagram.com', 'whatsapp': 'whatsapp.com', 'messenger': 'messenger.com',
    'telegram': 'telegram.org', 'tiktok': 'tiktok.com', 'twitter': 'twitter.com', 'linkedin': 'linkedin.com',
    'netflix': 'netflix.com', 'spotify': 'spotify.com', 'amazon': 'amazon.com', 'ebay': 'ebay.com',
    'aliexpress': 'aliexpress.com', 'alibaba': 'alibaba.com', 'walmart': 'walmart.com', 'dhl': 'dhl.com',
    'fedex': 'fedex.com', 'usps': 'usps.com', 'dpd': 'dpd.com', 'omniva': 'omniva.lt', 'lpexpress': 'lpexpress.lt',
    'postnl': 'postnl.nl', 'royalmail': 'royalmail.com', 'chase': 'chase.com', 'wellsfargo': 'wellsfargo.com',
    'citibank': 'citibank.com', 'hsbc': 'hsbc.com', 'barclays': 'barclays.co.uk', 'santander': 'santander.com',
    'swedbank': 'swedbank.lt', 'luminor': 'luminor.lt', 'revolut': 'revolut.com', 'paysera': 'paysera.com',
    'binance': 'binance.com', 'coinbase': 'coinbase.com', 'kraken': 'kraken.com', 'metamask': 'metamask.io',
    'trustwallet': 'trustwallet.com', 'ledger': 'ledger.com', 'blockchain': 'blockchain.com', 'steam': 'steampowered.com',
    'steamcommunity': 'steamcommunity.com', 'epicgames': 'epicgames.com', 'roblox': 'roblox.com', 'discord': 'discord.com',
    'adobe': 'adobe.com', 'dropbox': 'dropbox.com', 'docusign': 'docusign.com', 'zoom': 'zoom.us', 'yahoo': 'yahoo.com',
    'booking': 'booking.com', 'airbnb': 'airbnb.com', 'uber': 'uber.com', 'wolt': 'wolt.com',
    'americanexpress': 'americanexpress.com', 'mastercard': 'mastercard.com', 'stripe': 'stripe.com',
    'shopify': 'shopify.com', 'github': 'github.com', 'openai': 'openai.com', 'chatgpt': 'chatgpt.com',
    'netflix': 'netflix.com', 'disney': 'disneyplus.com', 'vinted': 'vinted.com', 'allegro': 'allegro.pl',
    'ing': 'ing.com', 'n26': 'n26.com', 'wise': 'wise.com', 'seb': 'seb.lt', 'citadele': 'citadele.lt',
}


def host_of(url):
    h = url.split('://', 1)[-1].split('/', 1)[0].split('?', 1)[0].split('#', 1)[0].split('@')[-1].split(':')[0].lower()
    return h[4:] if h.startswith('www.') else h


def main():
    df = pd.read_csv(ROOT / 'data/processed/train.csv')
    df['host'] = df.url.map(host_of)
    ph, lg = df[df.label == 1], df[df.label == 0]

    def rate(mask):
        return {'phish': round(float(mask[df.label == 1].mean()), 4), 'legit': round(float(mask[df.label == 0].mean()), 4),
                'n': int(mask.sum())}

    tld = df.host.str.extract(r'\.([a-z0-9-]+)$')[0]
    tlds = {}
    for t, g in df.groupby(tld):
        if len(g) >= 150: tlds[t] = {'phishing_share': round(float(g.label.mean()), 3), 'n': int(len(g))}
    sub_depth = df.host.str.count(r'\.') - df.domain.str.count(r'\.')
    feats = {
        'hyphens2': rate(df.host.str.count('-') >= 2),
        'digits_in_name': rate(df.domain.str.split('.').str[0].str.contains(r'\d')),
        'long_host': rate(df.host.str.len() > 30),
        'subdomains2': rate(sub_depth >= 2),
        'punycode': rate(df.host.str.contains('xn--')),
        'platform': rate(df.host.apply(lambda h: any(h == p or h.endswith('.' + p) for p in PLATFORMS))),
    }
    words = {w: rate(df.host.str.contains(w, regex=False)) for w in WORDS}
    words = {w: v for w, v in words.items() if v['n'] >= 30 and v['phish'] >= 4 * max(v['legit'], 1e-4)}
    out = {'source': 'PhiUSIIL train split (hosts)', 'rows': len(df), 'base_phishing_share': round(float(df.label.mean()), 3),
           'tlds': tlds, 'features': feats, 'words': words, 'brands': BRANDS, 'platforms': PLATFORMS}
    (ROOT / 'scn/model/signals.json').write_text(json.dumps(out, separators=(',', ':')))
    (ROOT / 'reports/signals_report.json').write_text(json.dumps(out, indent=1))
    print('base', out['base_phishing_share'], 'tlds', len(tlds))
    print(json.dumps(feats, indent=0))
    print({w: (v['phish'], v['legit']) for w, v in words.items()})
    print({t: tlds[t] for t in ['com', 'xyz', 'top', 'lt', 'edu', 'org', 'info', 'online', 'app', 'io', 'de', 'ru'] if t in tlds})


if __name__ == '__main__':
    main()
