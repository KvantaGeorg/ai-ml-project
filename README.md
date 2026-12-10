# SCN · scan before you open

Scan a QR code and see where it leads before you open it. Live: **https://scn.qntm.lt**

- Reads the link inside the QR code and scores the address with three models (byte CNN, byte Transformer, TF-IDF
  logistic regression) and a learned second stage (site popularity, brand imitation). All of it runs in the browser.
- Deep check (server): phishing feeds, domain age, HTTPS certificate, redirect chain.
- Non-link QR codes (Wi-Fi, SEPA payment, phone, SMS, crypto) are explained instead of scored.

PhiUSIIL test (2024, the fair set): F1 0.748, ROC AUC 0.874, 4.0% false alarms. Fresh 2026 holdout: F1 0.875, ROC AUC 0.959,
5.4% false alarms (optimistic: its safe sites come from the same popularity list the model uses). 90% of phishing
reported after training is caught.
Details and limits: [model card](docs/MODEL_CARD.md) · [project journey](docs/JOURNEY.md) · [where it fails](https://scn.qntm.lt/errors).

## Five documented failures

Five real addresses from the PhiUSIIL test set (34,649 addresses on 29,638 sites that the model never saw in training)
that the live model gets wrong at threshold 0.5. The model reads only the site name: not the page, and not the part of
the link after the first `/`.

| # | Input | The model said | Correct | Why it failed |
|---|---|---|---|---|
| 1 | `posta-romana.ro` | Phishing (61%) | Safe | The Romanian Post. The name has a hyphen and the site is not in our popularity list, so nothing lowers the score. The CNN gives 75%, the baseline only 19%. |
| 2 | `sparkasse-bank-malta.com` | Phishing (82%) | Safe | A real bank. "bank" plus two hyphens is a common pattern in fake bank names; the baseline gives 81%. |
| 3 | `acyes.org/king/chase/user/` | Safe (3%) | Phishing | A fake Chase bank page on another site. The only sign, the word "chase", is in the path, and the model does not read the path. |
| 4 | `med.oit.ac.jp/.well-known/pki-validation/new/mime/mime.php` | Safe (0.1%) | Phishing | A hacked university site. The name is honest and the site is in the popularity list, which lowers the score more. |
| 5 | `formaloo.net/attmail876` | Safe (27%) | Phishing | A fake AT&T mail form on a free form builder. The name of the service looks normal; the form is in the path. |

Rows 1 and 2 are false alarms on real organisations. Rows 3 to 5 are misses where the phishing page is on a hacked site
or on a free service. More examples from the 2026 holdout: [where it fails](https://scn.qntm.lt/errors).

## Ask Claude (second opinion)

Under the deep check there is an "Ask Claude" button. Claude gets only the link (without the part after "?";
e-mails and codes masked), never opens the page, and answers phishing / safe / unsure with one reason. It is shown
next to our result and is not part of our score or our test numbers. Code: `scn/api/ai.js`. It needs
`ANTHROPIC_API_KEY` in the Vercel project settings; without it the button says "not configured".

## Run locally

```bash
python3 -m http.server 8766 --directory scn    # http://localhost:8766
```

## Retrain and test

```bash
pip install -r requirements-lock.txt
bash scripts/rebuild_all.sh                    # needs the raw data in data/raw (not in git)
node --test scn/tests/*.test.js                # security, QR parser, browser = Python
```

Deploy: Vercel, root directory `scn`, no build step.

Data: [PhiUSIIL](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset) (CC BY 4.0), PhishTank, OpenPhish, Tranco.
QR decoder jsQR (Apache-2.0), font Geist (OFL).

Team: [@KvantaGeorg](https://github.com/KvantaGeorg), [@Bohdan-Shablii](https://github.com/Bohdan-Shablii), [@Maksym7M](https://github.com/Maksym7M).
