# LinkLens

Scan a QR code before opening its link. A student ML project with a trained CNN and a logistic regression baseline.

## Run

Python 3.12 recommended.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m uvicorn server:app --host 127.0.0.1 --port 8502 --no-access-log
```

Open http://localhost:8502. On this Mac you can also double-click `run.command`.

## Phone camera

Open the app over HTTPS on your phone, tap **Scan QR code**, and allow camera access. The rear camera is preferred. QR decoding runs on the device; only the decoded URL is sent to the model. Photo upload and camera switching are available as fallbacks.

For a temporary demo, run `cloudflared tunnel --url http://localhost:8502`. Set `LINKLENS_PUBLIC_URL` before starting the server, or put the generated HTTPS URL in `.public-url` (git-ignored). **Open on phone** displays its QR code. The temporary link works only while the host and tunnel are running; this is not permanent hosting.

## Models and evidence

Models classify hostnames, not page content. Scores are not safety probabilities. Historical-dataset bias and ordinary-subdomain false alarms remain. [Training, evaluation and limitations](docs/training.md).

The original Streamlit research interface remains available with `streamlit run app.py`.

## Design and dependencies

Visual reference: the team's QNTM business site. QR decoder: jsQR (Apache-2.0); font: Geist (SIL OFL). Licenses are bundled under `web/vendor` and `web/fonts`.

[Dataset: PhiUSIIL, UCI, CC BY 4.0](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset).

## SCN (static web version)

`scn/` is a static build: the CNN and baseline run in the browser (plain JavaScript, scores match Python to 1e-5). No server or external API.

```bash
.venv/bin/python scripts/export_web.py          # rebuild scn/model/*.json after retraining
python3 -m http.server 8766 --directory scn     # http://localhost:8766
```

Deploy: Vercel project with root directory `scn`, framework "Other", no build command.
