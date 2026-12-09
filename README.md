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
