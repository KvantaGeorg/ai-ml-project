# Project journey: what we tried, what we kept, and why

A running log of decisions, dead ends and pivots, for the defence and for the report.
Newest entries at the bottom. Numbers come from files in `reports/`.

## 1. TextLens (OCR) — started, then dropped (2 Dec)

- Repo started as a website template for text recognition (OCR): "TextLens", static HTML + Tesseract.js demo.
- Maksym prepared the IAM handwriting dataset (PR #1: `prepare_data.py`, PyTorch loader for CTC, augmentation).
  Good data engineering, but no model was trained on it.
- **Pivot:** the team switched to phishing detection from QR codes (LinkLens), a topic with a clear
  user story (scan a QR on a poster or menu → see where it leads → model flags risk). PR #1 is not used.

## 2. LinkLens v1: full-URL models — discarded (6 Dec)

- Dataset: PhiUSIIL (UCI, CC BY 4.0), ~235k URLs. Cleaned (invalid, >256 bytes, duplicates, conflicting labels).
- Split by **registrable domain** (GroupShuffleSplit 70/15/15, seed 42): no domain appears in two splits,
  so the model cannot memorise a site.
- First models read the full URL. Audit found **shortcuts**: every legitimate training URL used `https`
  and `www`, and legitimate URLs were mostly bare homepages. The model learned "http or a path = phishing"
  (it flagged `example.com/login` and Wikipedia article paths). Full-URL F1 0.85 looked good but was inflated.
- Decision: remove scheme, leading `www.` and path/query. Full-URL results kept in `reports/full_url_*`.

## 3. LinkLens v2: hostname-only models (6 Dec)

- Input = hostname (+ port), leading `www.` removed.
- Baseline: TF-IDF char 3–5-grams (60k features) + logistic regression.
- CNN from scratch: UTF-8 bytes → Embedding(257,24) → 2× Conv1d → global max pool → dense. 29.5k parameters.
- Both trained on the same stratified 60k training rows (CPU, ~minutes).
- Test (34,649 URLs): CNN F1 0.785, AUC 0.881; LR F1 0.780, AUC 0.897. CNN barely beats the baseline.
- Known limits: test was reused after the full-URL experiment (results exploratory); ordinary subdomains
  (`docs.python.org`) trigger false alarms; hostname-only cannot see phishing on a legitimate host.

## 4. App: Streamlit → Starlette → static site on Vercel (6–7 Dec)

- Streamlit prototype (`app.py`) first; then a mobile-first Starlette server (`server.py`) with an in-browser
  QR scanner (jsQR) styled after the QNTM site. Phone demo needed a temporary Cloudflare tunnel.
- torch is too large for Vercel serverless, so we **ported both models to plain JavaScript** (`scn/infer.js`):
  weights exported to JSON by `scripts/export_web.py`; scores match Python within 4e-6 on 990 test URLs,
  0 label flips. Branded **SCN**, deployed as its own Vercel project, permanent HTTPS at `scn.qntm.lt`
  (CNAME at the DNS host). Not part of the QNTM product code; the domain is only borrowed for the demo.

## 5. v3: fresh data, a transformer, calibration, explanations, deep check (7 Dec)

**Fresh, independent test set** (`scripts/fresh_data.py`, report `reports/fresh_data_report.json`).
PhishTank verified-online dump + OpenPhish feed (live phishing, downloaded 7 Dec) vs. Tranco top-1M
(sampled evenly from top 10k / 10k–100k / 100k–1M). Every domain seen anywhere in PhiUSIIL removed;
max 3 hosts per phishing domain. 10,678 phishing + 10,678 legitimate. Never used to choose anything.
Caveat found while building it: 26% of phishing hosts have a subdomain, 0% of Tranco rows do, so we also
report a "bare domains only" slice that removes that shortcut.

**Transformer** (`src/transformer.py`): bytes → Embedding(257,64) + learned positions, 2 pre-norm blocks
(4 heads, FFN 128, GELU), masked mean pool. Same 60k rows, 8 epochs, ~2 min on CPU. Best val F1 0.813.

**Calibration + ensemble** (`scripts/evaluate_v3.py`): logistic stacking on the three models' validation
logits. Its output is a calibrated probability. Weights: LR 0.79, transformer 0.38, CNN 0.23.

| Model | Old test F1 | Old test AUC | Fresh F1 | Fresh AUC | Fresh FPR |
|---|---|---|---|---|---|
| CNN | 0.785 | 0.881 | 0.839 | 0.905 | 0.156 |
| Transformer | 0.759 | 0.881 | **0.846** | 0.908 | **0.135** |
| Logistic regression | 0.780 | 0.897 | 0.794 | 0.866 | 0.247 |
| Ensemble (calibrated) | **0.822** | **0.915** | 0.824 | **0.911** | 0.242 |

What we learned:
- The models **do generalise** to phishing collected years later (fresh AUC ≈ 0.90), so they learned more than
  dataset artefacts.
- **What wins on old data does not win on new data.** The ensemble is best in-distribution, but it leans on
  logistic regression, which generalises worst; on fresh data the transformer alone is best. We kept the ensemble
  as the headline because it was chosen *before* looking at the fresh set; changing it now would turn the fresh
  set into another reused test.
- Calibration is good in-distribution (ECE 0.015) and worse on fresh data (ECE 0.11): base rate and domain mix
  shifted. Calibration is only valid on data like the calibration data.
- False alarms on fresh data are mostly Tranco domains that look odd: CDNs/DNS infra (`awsdns-33.net`), punycode
  (`xn--…`), betting sites, `.xyz`. Tranco ranks traffic, not trustworthiness, so some are label noise.
- Misses are mostly **hacked legitimate sites** (phishing in the path of an ordinary domain). A hostname model
  cannot see them by design; this motivates the deep check.

**Explanation**: occlusion. Remove one character, re-score, measure the change in ensemble **log-odds**
(probability saturates near 0/1, log-odds does not). Shown as red/green highlighting. Example: in
`paypa1-secure-login.xyz` the `.xyz` and `secure`/`login` push up; in `wikipedia.org` the `.org` pushes down.

**Browser port** of the transformer and ensemble: scores match PyTorch within 5e-6 on 534 fresh URLs, 0 flips
(`scripts/check_web_parity.js`). ~120 ms per URL including the explanation (24 extra re-scorings).

**Deep check** (`scn/api/check.js`, Vercel serverless function, only on button press):
OpenPhish feed, PhishTank checkurl, Google Safe Browsing (needs `GSB_API_KEY`), domain age via RDAP
(IANA bootstrap to find each registry), TLS certificate (trusted? issuer? age), redirect chain (headers only,
max 5 hops). SSRF protection: ports 80/443 only, every hop must resolve to a public IP.
Dead ends: `rdap.org` returned 403 to server requests → switched to the IANA bootstrap; PhishTank returns
`in_database: true` for Wikipedia (someone reported it) → only "verified and valid" counts as bad; for hosts on
shared platforms (`*.workers.dev`, `*.github.io`) domain age is meaningless → reported as such.
We do **not** merge these signals into the ML score: there is no labelled data to learn the weights, so they
are shown side by side.

**Deployment**: already permanent HTTPS on Vercel (`scn.qntm.lt`), so Render/Railway/HF Spaces were not needed.

Live check (7 Dec, scn.qntm.lt): `bit.ly/…` gets 99% from the ensemble. Link shorteners are frequent in phishing
data, so the hostname model treats the shortener itself as risky; it cannot know where this particular link goes.
The deep check resolves that: it follows the redirect and shows the real destination. Good example of why the
two layers (ML on the hostname + live signals) complement each other.

Google Safe Browsing setup (7 Dec): separate Google Cloud project `scn-safebrowsing`, Safe Browsing API enabled,
**no billing account attached** (free). Google allows the Safe Browsing API for non-commercial use only; commercial
use would need the paid Web Risk API. The key lives only in Vercel as `GSB_API_KEY`, never in the repo.
Verified after redeploy: `wikipedia.org` → "No match"; Google's test URLs
`malware.testing.google.test/testing/malware/` → MALWARE and `testsafebrowsing.appspot.com/s/phishing.html` →
SOCIAL_ENGINEERING. The key restriction (Safe Browsing API only) keeps a leaked key useless for anything else.

### Known-domain rule and redirect unwrapping (7 Dec, before the defence)
While making test QR codes we found that the models flag big brands: google.com 0.87, amazon.com 0.73,
facebook.com 0.56, microsoft.com 0.54. Reason: brand names are the most common tokens inside phishing hostnames
(`google-login-verify…`), and a model that only reads the string cannot know that the bare brand domain is real.

Fix (`scripts/build_allowlist.py`, mirrored in `scn/infer.js`). This is a product rule in front of the models, not a model:
- If the host (without `www.`) **is** the registrable domain and it is in the **Tranco top 10k**, it is shown as a
  "Known popular domain". The model score is still shown ("the models alone would say 87%").
- Subdomains (`docs.google.com`, `x.github.io`) still go to the models: phishing on hosted subdomains is common.
- 17 link shorteners in the top 10k (bit.ly, t.co, …) are excluded: the domain says nothing about the destination.
- Checking which fresh phishing rows the rule would let through showed a second pattern: **open redirects on
  trusted domains** (`google.lt/url?q=https://…b-cdn.net`, `vk.ru/away.php?to=…netlify.app`, `google.nl/amp/…`).
  So a link that carries another full address is never allowlisted. The app extracts the destination and scores
  that instead ("passes through google.lt and forwards to …").

Effect (`reports/allowlist_report.json`):
- Fresh set: 925 of the ensemble's false positives are fixed, and 23 of 10,678 phishing rows are let through.
  Those are user content on big platforms (padlet, coda, telegra.ph, gravatar) and a few odd labels.
- FPR 0.242 → 0.156, F1 0.824 → 0.859. **Optimistic**: the legitimate rows were sampled from the same Tranco list
  (one third from the top 10k), so we report the model metrics unchanged and present this only as the product effect.
- PhiUSIIL test: 9 phishing and 191 legitimate rows hit the rule.

### Scanner reliability and the risk gauge (7 Dec)
Phone test: some codes from the test sheet (ktu.edu and others) did not scan in SCN but did in the phone camera.
Cause, reproduced offline: jsQR decoded the whole camera frame downscaled to 720 px. With several QR codes in
view, the neighbours' finder patterns confuse it, and each code gets small. Simulation (each of the 12 sheet codes
centred in a 1280×720 frame with its neighbours visible): old pipeline **0/24** decoded.
Fix in `scn/app.js`:
- Decode the **centre crop** of the frame, cycling through crop sizes 50% → 72% → 36% → 100%, at most 640 px.
  The scan frame overlay was shrunk to match. Simulation: **24/24**, mostly on the first pass, 4–23 ms per frame.
- Use the browser's native **BarcodeDetector** first where it exists (Chrome on Android). It handles several
  codes, and we pick the one nearest the centre.
- Camera asks for 1080p with continuous focus. Scanning every ~40 ms instead of 140 ms. Short vibration on success.
- Photo upload tries native → all crops → full image.

Risk display: the headline is now "Estimated phishing risk" with a 0–100 gauge, a Low / Uncertain / High chip
(<30 / 30–70 / >70) and a disclaimer: approximate, text-only prediction, wrong on roughly 1 link in 6 in our
tests (accuracy 0.81 fresh, 0.87 PhiUSIIL test). Known domains show "<5%", based on data: among known-domain links
in our sets, 0.6% (fresh) and 4.5% (PhiUSIIL test) were phishing.

### v4: honest calibration and the "Why" panel (7 Dec, night before the defence)
Feedback from using it: the output felt flat (">99%", "<5%", "Known"). Measured on the fresh set: the extremes were
reliable (>95% → 96% really phishing), but the middle was not: "70%" was really ~30%, "89%" ~55%. The v3
calibration was learned on PhiUSIIL, and on 2026 data the ensemble was over-confident.

**Recalibration** (`scripts/recalibrate_v4.py`): the fresh set is split 50/50 by registrable domain. Three options
were compared by 5-fold grouped CV inside the calib half: v3 as is (log loss 0.431), Platt on v3 (0.352), and
re-stacking the three model logits (0.332, chosen). The model was then evaluated once on the holdout half:

| | F1 | AUC | False alarms | ECE |
|---|---|---|---|---|
| v3, fresh holdout | 0.824 | 0.911 | 24.0% | 0.111 |
| **v4, fresh holdout** | **0.861** | **0.914** | **6.4%** | **0.016** |
| v3, PhiUSIIL test | 0.822 | 0.915 | | 0.015 |
| v4, PhiUSIIL test | 0.771 | 0.903 | | 0.074 |

New weights: Transformer 0.48, CNN 0.23, LR 0.14 (v3 leaned on LR at 0.79). On the fresh data the neural models
generalise better than n-grams. Trade-off, stated openly: v4 fits 2026 links and is worse on the old dataset.
Caveat: the fresh set is 50/50, so in real traffic, with less phishing, true probabilities would be lower.
The base models were not retrained.

**"Why" panel** (`scripts/build_signals.py` → `scn/model/signals.json`, logic in `scn/infer.js`): plain-language
signals, each with numbers from the PhiUSIIL train split (163k hosts). For example: .xyz 99% phishing (n=1,070),
.edu 0.4%, 2+ hyphens in 13% of phishing vs 0.7% of legit hosts, words like login/secure/verify.
**Lookalike detection** against 80 most-imitated brands: homoglyphs (paypa1, rnicrosoft, amaz0n, g00gle),
one-character typos (OSA distance), brand name inside someone else's domain (swedbank-lt.com, revolut-help.com),
and a softer warning for a brand with another ending (paypal.de). Official and known domains are skipped
(microsoftonline.com, apple.com).
The panel does not change the number. When the models are unsure but a lookalike is found, the verdict says so
and the chip shows "Imitates a brand". Example: rnicrosoft.com gets 17% from the models, and the panel catches it.
This is the main demo point: ML and rules complement each other.
The test sheet got a 4th row of lookalikes with mid scores.

### Clearer result screen (8 Dec, night)
The result now reads top-down:
- an action line (🔴 "Do not enter passwords or card details here" / 🟡 "Not sure, check the address" / 🟢 "No clear warning signs");
- the number with its meaning ("Of 100 links that scored like this in our tests, about N were phishing");
- model agreement in one line ("All 3 models agree" / "The models disagree (1 of 3)");
- the top 3 reasons, the rest behind "Show more";
- the deep check summarised ("2 of 6 checks found problems");
- the technical parts (character highlight, three scores) folded under "How the model saw it".
**Strict mode** toggle: yellow from 15% / red from 50% (normal: 30% / 70%). On the v5 holdout, normal mode warns on
87% of phishing and 11% of normal sites; strict mode on 94% and 41%.

### v5: retrained base models (8 Dec, night)
Until v4 the three base models had only seen PhiUSIIL; fresh data was used only for calibration.
`scripts/build_v5_data.py` → `scripts/train_v5.py`:
- **Splits by domain:** fresh holdout = the same half as v4 (never touched). The calib half is split into
  fresh_train (70%, training) and fresh_stack (30%, epoch choice and ensemble fit).
- **Label cleaning (rules fixed before seeing any model output):** 147 Tranco "legitimate" rows with gambling
  vocabulary dropped (Tranco ranks popularity, not safety). Lookalike rules were tried for cleaning too, but they
  hit real corporate domains (microsofttranslator.com, alibabagroup.com), so only gambling was used.
- **Synthetic data:** 2,214 lookalikes (homoglyphs, typos, brand+word, brand as subdomain) for 56 brands, plus 5,367
  legitimate brand and popular domains. Lookalikes of the other **25 brands** were held out as a generalisation test.
- Training: 60k PhiUSIIL + fresh_train ×3 + synthetic = 89,838 rows. Same architectures and hyperparameters.
  About 6 minutes on CPU.

Results (fresh holdout, 10,683 links, evaluated once):
| | F1 | AUC | False alarms | ECE |
|---|---|---|---|---|
| v4 | 0.861 | 0.914 | 6.4% | 0.016 |
| **v5** | **0.887** | **0.939** | **4.1%** | **0.008** |
- PhiUSIIL test: F1 0.771 → 0.779, AUC 0.903 → 0.906 (the old-data trade-off of v4 is partly recovered).
- Lookalikes of **unseen** brands caught: 68% → **80%**. Official brand domains flagged: 44% → 30%; the known-domain
  rule covers most of the rest.
- New weights: CNN 0.34, Transformer 0.38, LR 0.36. All three now contribute about equally.
- Browser parity: JS vs PyTorch max difference < 4e-6 on 214 links, 0 flipped decisions.

### Learned deep check: domain age (8 Dec, night)
`scripts/collect_rdap.py`: RDAP registration dates for 2,400 fresh domains (1,200 fit from fresh_stack,
1,200 eval from the holdout). 1,373 OK, 381 TLDs without RDAP, the rest failed or were not found.
Feeds were not used as features (they are the label source), and neither were live TLS/redirect checks (many
phishing sites are already offline, a biased signal).
First attempt: an "age unknown" flag got a large weight. This is a dataset artefact (unknown age depends on
TLD and takedowns), so the model is now fitted and applied **only when the age is known**.
`scripts/train_deepcheck.py`, evaluated on 670 holdout domains with a known age:
| | F1 | AUC | Recall | False alarms |
|---|---|---|---|---|
| Hostname only | 0.736 | 0.853 | 61% | 2.7% |
| **+ domain age** | **0.776** | **0.903** | **68%** | 3.3% |
Median age: phishing 205 days, legitimate 14.6 years. This subset is harder than the full set: these are the
links that survive in RDAP, often older hacked domains. Shown after Deep check as
"Risk with domain age: 78% → 97% (registered 12 days ago)". Skipped for known domains and redirects.
Small sample. It is a demonstration that the second layer can learn, not a final model.
