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

## v6 (8–10 Dec, branch `v6`; v5 stays live on scn.qntm.lt as the fallback)
Plan by Bohdan: hard negatives + fresh feeds, real-world (low-prevalence) metrics, clearer verdicts, non-URL QR codes.
Rules: never touch the fresh holdout, dedupe all new data by registrable domain, model freeze 9 Dec 20:00.
GitHub check: nothing new on `main`; the only other remote branch (`data/iam-preparation`) is an unrelated IAM
handwriting project, so nothing was pulled.

### Feed snapshots for a temporal test
`scripts/snapshot_feeds.py --tag am|pm` saves PhishTank + OpenPhish with a timestamp to
`data/raw/snapshots/<date>_<tag>/`. First snapshot: 42k PhishTank lines, 300 OpenPhish; 210 + 300 URLs are new
since the 7 Dec download. Phishing that appears **after** training is the honest "future" test.

### Legitimate subdomains (hard negatives)
Problem: in the fresh data 26% of phishing hosts have a subdomain, 0% of legitimate ones (Tranco lists bare
domains). The model can learn "subdomain = phishing".
crt.sh (planned source) answered with HTTP 502 / timeouts, so `scripts/collect_legit_subdomains.py` uses Tranco's
"top 1M including subdomains" list instead. Filters, in order: real subdomain only → no shared platforms where
anyone can create a subdomain (cloud, site builders, dynamic DNS) → no domain from the fresh holdout or PhiUSIIL
test → no domain seen in any phishing feed → main domain must be in the normal Tranco top 200k → no gambling →
looks human-facing (≤ 50 chars, ≤ 4 labels, no label > 20 chars, ≤ 30% digits) → max 8 per domain.
Result: **40,000 subdomains from 23,772 sites** (`api.`, `app.`, `login.`, `secure.`, `portal.`, `moodle.`…).
The first version had DNS/ad-infrastructure noise and wildcard spam; the popularity and human-facing filters fixed most of it.

### Real-world metrics (prevalence)
`scripts/prevalence_metrics.py`. The holdout is 50% phishing; real scans are mostly safe. With π = 3% phishing:
| Threshold | Recall | Precision | False alarms per 1000 scans | Caught / missed per 1000 |
|---|---|---|---|---|
| 0.3 | 87% | 19% | 111 | 26 / 4 |
| 0.5 | 83% | 39% | 39 | 25 / 5 |
| 0.7 | 79% | 57% | 18 | 24 / 6 |
(π = 1%: precision 17% at 0.5; π = 5%: 52%.) A 4% false-alarm rate sounds small, but when phishing is rare,
most red verdicts are false alarms. This is the main reason for the known-domain rule and the deep check.

**v5 on the 40k legitimate subdomains: 66% flagged at 0.5** (mean score 0.62). This confirms the shortcut and is the
baseline v6 has to beat.

**Prior shift check:** the ensemble was fitted on 51% phishing, so its probability means "if half the links were
phishing". Adding log(π/(1−π)) − logit(0.51) to the logit (−3.5 for π = 3%) restates it for real life. Checked
on the holdout re-weighted to 3% phishing: ECE 0.002 (predicted vs actual matches in every band).
A raw 0.5 becomes 3%, 0.9 becomes 21%, 0.99 becomes 75%.

### App: real-life chance instead of the 50/50 test score (prior shift)
The big number on the result screen is now the **real-life chance of phishing**, assuming 3 in 100 scanned links
are phishing: logit + log(0.03/0.97) − logit(0.51). The raw score is still shown in small text as "Test score X%
(on our 50/50 test set)" and still moves the bar. Red/amber/green decisions keep the same raw thresholds, so the
verdicts do not change; only the number and its explanation do. The text compares to the usual rate:
"…about 43 in 100 links that score like this are phishing — 14× the usual rate."
| Link | Test score | Real-life chance |
|---|---|---|
| ktu.edu | 1% | < 0.1% |
| moodle.usherbrooke.ca | 20% | 0.8% |
| menu.restaurant-vilnius.lt (made up) | 80% | 10% |
| paypa1-secure-login.com | 96% | 43% |
| login-microsoftonline-auth.xyz | 97% | 52% |
Why: on a 50/50 test set 96% sounds certain, but in real life even a strong warning is right only about half the
time. This is the honest number. The deep-check "chance with domain age" is shifted the same way (that model
was fitted on 35% phishing; `fit_phishing_share` is now saved in deepcheck.json). Strict-mode info now says
"per 1,000 scans with 30 phishing links: about 26 caught, 111 false alarms". Disclaimer: misses about 1 phishing
link in 6, warns on about 4 in 100 safe sites. Script/CSS URLs versioned `?v=v6` so phones get the new code.
Note: the made-up restaurant subdomain getting red is the subdomain shortcut that the v6 training data targets.

### v6: retrained with real subdomains (8 Dec)
`scripts/train_v6.py`: v5 training data + legitimate subdomains, same architectures, same fresh_stack for epoch
choice and the ensemble (so the probability and the app's prior shift keep their meaning). Subdomains are split by
main domain: 80% for training, **20% (7,923, other sites) as a test**. Temporal test: 309 phishing domains first
reported after our 7 Dec download and seen nowhere in training (from the feed snapshot).

Two runs:
- **v6 (all 32k subdomains):** the shortcut flipped. Almost all new legitimate examples had a subdomain, so bare
  domains started to look suspicious: holdout false alarms 4.1% → 6.2%. Not used.
- **v6b = v6 used now (16k subdomains + the bare main domain of each, 27.6k rows):** pairing makes "has a subdomain"
  carry no signal among legitimate sites.

| | v5 | v6 |
|---|---|---|
| **Real subdomains flagged (unseen sites)** | **66%** | **6.4%** |
| Official brand domains flagged | 30% | 2% |
| Lookalikes of unseen brands caught | 80% | **86%** |
| New phishing after training (temporal, recall) | 89.6% | 89.3% |
| Fresh holdout F1 / AUC / false alarms | 0.887 / 0.939 / 4.1% | 0.865 / 0.928 / 5.7% |
| Holdout, bare hosts only: F1 / AUC | 0.861 / 0.925 | 0.861 / **0.929** |
| PhiUSIIL test F1 | 0.779 | 0.745 |

**Why the holdout looks worse:** the holdout has the same bias: 23% of its phishing has a subdomain, 0% of its
legitimate sites do. v5 catches 95% of subdomain phishing there simply because "subdomain = phishing" is always
right in that set. On bare hosts only (where the shortcut cannot help) v6 is equal (F1) or better (AUC). In real
life the shortcut costs 66% false alarms on real subdomains. PhiUSIIL has the same collection bias.
So the holdout is no longer a fair final judge on its own: we report it together with the subdomain test.

The learned deep check was refitted on v6 logits (same RDAP data): hostname only AUC 0.841 → + age 0.890.
(This subset comes from the biased holdout, so it is lower than with v5.)
JS vs PyTorch parity on 534 links: max difference < 1e-5. App: model files `?v=v6`, table shows v5 and v6 with a
new "Real subdomains flagged" column. Backups: model/v5/ (v5), model/v6b/ (v6), model/v6/ (the rejected run).

In the app: menu.restaurant-vilnius.lt red → amber (36% test score), pay.manopaslaugos.lt red → green (19%),
phishing examples stay red (97–99%). Still open: swedbank.lt gets amber (47%), because it is not in the Tranco
top 10k → a Lithuanian allowlist is next.

### Lithuanian allowlist (8 Dec)
Problem: the known-domain rule used only the global Tranco top 10k, which has just 10 .lt domains
(swedbank.lt is #21,672), so swedbank.lt got amber (47% test score). We demo and test in Lithuania.
`scripts/build_allowlist.py` now adds a regional list:
- .lt domains in the Tranco top 300k (245 new), plus a hand-checked list of key Lithuanian services (banks, post,
  shops, telecoms, state portals, universities), each of which must also be in the Tranco top 1M (45 of 48 are;
  medicinosbankas.lt, paysera.lt and siauliubankas.lt are not and were left out);
- dropped if the domain appears in any phishing data we have (PhiUSIIL, fresh feeds, snapshots): blogspot.lt, jw.lt,
  **loca.lt** (localtunnel, a tunnelling service phishers use) and yn.lt; and gambling: 7bet.lt, loto.lt, olybet.lt.
Result: **251 Lithuanian domains** added. Same rule as before: only the bare domain is trusted, links that carry
another address are scored by their destination. No new phishing row in our data is allowlisted.
In the app: swedbank.lt, seb.lt, epaslaugos.lt, lrt.lt → green "Known site"; swedbank-lt.verify-id.top (89%),
swedbank.lt.login-secure.com and a Google redirect to the fake stay red. ib.swedbank.lt (a subdomain) is still
amber (2.5% real-life chance), because subdomains are not trusted by the rule.

### Subdomain trust for known sites (8 Dec)
A subdomain of a known domain (ib.swedbank.lt, moodle.ktu.edu, login.microsoftonline.com) now counts as known,
except for **243 domains in `no_subdomain_trust`**: 200 where our phishing data contains phishing on a subdomain
(google.com via Sites/Forms 5,640 rows, weebly.com, adobe.com, godaddysites.com, sharepoint.com, office.com…)
plus shared hosting/cloud platforms. Their subdomains still go to the models (sites.google.com/… 49% → red,
mysite.weebly.com 55% → red). Data-driven: the rule is "trust only where we have never seen abuse".
Known issue: alice.github.io is shown as "imitates a brand" (github): the lookalike check, not the models.

## From rules to learning (8 Dec, afternoon)
Question from the team: does SCN work because of the models or because of hand-written rules? Two answers:
an **ablation** that measures every rule, and a **learned stage 2** that replaces the known-domain rules.

### Learned stage 2: popularity as a feature, not a rule
`scripts/train_stage2.py`. The rules encoded knowledge the address text cannot carry (is the site popular? is it a
platform where anyone can publish?). Stage 2 is a small logistic regression that gets this knowledge as features:
the v6 address score z, `ranked` (registrable domain in the Tranco top 100k, or .lt in the top 300k), popularity
for a bare domain, popularity for a subdomain, "phishing seen on subdomains of this domain in TRAINING data", and z × popularity.

**Leak found and avoided:** in our fresh data 100% of legitimate rows come from Tranco and 95% of phishing does
not, so "is ranked" alone would separate them and show fake 99% scores. In PhiUSIIL the ranked shares are similar
(legit 33%, phishing 31%; in the top 100k phishing is even more common, 27% vs 10%: phishing hides on big
platforms). So stage 2 is fitted on PhiUSIIL val (never used by v6) + fresh_stack + 4k legitimate subdomains
that v6 did not see, with old and fresh data weighted 50/50. The fair test for popularity is PhiUSIIL test.

Iterations:
1. With a plain "has subdomain" feature, stage 2 relearned the PhiUSIIL shortcut (+1.6): real subdomains flagged
   10.7%. Removed: the address score already sees the subdomain.
2. Split popularity into bare vs subdomain: the model learned by itself that **a popular bare domain is safer
   (−0.6) but a subdomain of a popular platform is riskier (+1.2)**: sites.google.com, *.wix.com. This is
   exactly what the hand rules said, now as learned weights.
3. Weighted old/fresh data 50/50 and added z × popularity.

### Ablation (threshold 0.5)
| | A. models only | B. + known-domain rule | C. + subdomain trust | **D. stage 2, learned, no rules** |
|---|---|---|---|---|
| PhiUSIIL test F1 / recall / false alarms (fair) | 0.745 / 61% / 1.6% | 0.745 / 61% / 1.6% | 0.745 / 61% / 1.6% | 0.747 / **63%** / 4.0% |
| Fresh holdout F1 / false alarms (optimistic) | 0.865 / 5.7% | 0.868 / 5.0% | 0.868 / 5.0% | **0.876** / 5.5% |
| Real subdomains flagged | 6.4% | 6.4% | 4.9% | **2.4%** |
| New phishing after training caught | 89.5% | 89.5% | 89.5% | 89.5% |
| Lookalikes of unseen brands caught | 86% | 86% | 86% | **89.5%** |
| Official brand domains flagged | 2% | 2% | 0% | 2% |
What this says: **most of the work is done by the models** (A). The rules change little on the test sets: they
matter for the demo cases (bare brand domains, .lt banks). Stage 2 matches the rules without any hand-written
trust list and is better on subdomains and lookalikes; its cost is more false alarms on old PhiUSIIL data.
The lookalike detector (Why panel) stays as an explainable detector next to the models.

### In the app
- Verdict = stage 2 probability (calibrated on the 50/50 fresh holdout, ECE 0.03, so the real-life prior shift
  still applies). No allowlist decides anything any more; the chip says "Popular site" when the learned model
  lowered the risk because of popularity, and the Why panel explains it ("swedbank.lt is #21,672 in Tranco. The
  learned model lowers the risk for that." / "Subdomain of a big platform (google.com)… phishing is often published
  on subdomains of big platforms").
- JS vs Python parity for stage 2: our JS registrable-domain function treats weebly.com, sharepoint.com,
  godaddysites.com and 000webhostapp.com as private suffixes, the Python PSL snapshot does not. Stage 2 in the
  browser now uses the Python view for these four, so features match (max difference 7e-7 on the spot check).
- Lookalike fix: brand words inside a public suffix no longer count (alice.github.io is not "using the brand github").

### Non-web QR codes (scn/payload.js)
QR codes that are not links are no longer rejected. The app shows exactly what the code would do, plus the scam
that typically uses that type. These are facts, not predictions:
- **SEPA payment (EPC "BCD")**: recipient, IBAN, amount, reference; **IBAN checksum is verified** (mod 97) →
  invalid IBAN is red ("this account number cannot exist"). Valid → amber "check who gets the money" (fake parking
  meter and invoice stickers).
- Wi-Fi (warns on open networks), phone, SMS (paid subscriptions), e-mail, crypto payment (red: irreversible),
  2FA setup codes (amber: account linking scams), contact cards, locations, javascript:/data: links (red).
- Text with a link inside: the link is checked and the text shown.

### Automatic deep check and short links
Deep check now starts by itself for link shorteners, links that forward to another address, and unsure scores
(30–70%). Shorteners (bit.ly, qrco.de, me-qr.com…) get amber "Short link" because the address says nothing.
When deep check finds that a link ends on a **different site**, the app scores that destination and re-renders the
verdict: bit.ly/… → swedbank-lt.verify-id.top → 96%, "Imitates a brand".
Full stage 2 parity (600 random links from PhiUSIIL test and the fresh holdout): 0 errors, **0 flipped decisions**,
max difference 5e-4 (one very long IPFS host; model weights are rounded to 6 digits in the web export).
A second PSL mismatch was found and fixed first: dynamic-DNS/cloud suffixes that Python knows as private
(kamoguva.home-webserver.de) but the short JS list does not; 1,230 such suffixes are now shipped for stage 2.

### v6 in production (9 Dec)
`v6` fast-forwarded into `main` (a157599) and pushed; Vercel deployed it to scn.qntm.lt (app.js?v=v6.9,
stage2.json and popularity.json served, deep-check API answering). v5 remains in git history as the fallback.

### Second feed snapshot and temporal test (9 Dec)
`snapshot_feeds.py --tag pm` → data/raw/snapshots/2026-12-08_pm (42k PhishTank lines, 300 OpenPhish).
Phishing domains reported after our 7 Dec download and never seen in training (one link per domain), caught at 0.5:
| | v5 | v6 | v6 + stage 2 (live) |
|---|---|---|---|
| All new (679 domains) | 91.0% | 89.7% | 90.6% |
| Only new in the second snapshot (358) | 91.9% | 89.7% | **91.9%** |
"Tomorrow's phishing" is caught about as well as the holdout: the models did not just memorise the training feeds.
v6 gives up ~1 point here for far fewer false alarms on real subdomains (66% → 2.4% with stage 2).

## v7 experiment: more data (9 Dec) — not promoted
`scripts/build_v7_data.py` + `train_v6.py --phiusiil 120000 --extra-phish data/processed/v7_new_phish.csv --tag v7`.
**Hard negatives from Tranco were dropped.** Idea: take popular sites (Tranco 10k–300k) that v6 flags and train on
them as legitimate. v6 flagged 6.8% of 60k such domains, but looking at them, most are junk:
`1xlite-368592.top` (betting mirror), `888338666.xyz`, `polototo60.site`, `2stdeals-billionsale.icu`. Even after a
filter, the majority looked like spam/malicious infrastructure. Tranco measures traffic, not safety, so these
labels are wrong: v6 is mostly RIGHT on them. Lesson for the defence: part of our "false alarms" on Tranco-based
test sets are label noise, not model errors.
What v7 did add: 2,078 phishing domains from the first feed snapshot (×2) and 120k instead of 60k PhiUSIIL rows
(181,629 training rows). The second snapshot stayed out: temporal test = 360 domains first seen there.
| | v6 (live) | v7 |
|---|---|---|
| Fresh holdout F1 / AUC / false alarms | 0.865 / 0.928 / 5.7% | 0.864 / 0.927 / **5.3%** |
| PhiUSIIL test AUC / false alarms | 0.880 / 1.6% | **0.898 / 0.9%** |
| Lookalikes of unseen brands caught | **86%** | 82% |
| Real subdomains flagged | 6.4% | 6.7% |
| New phishing (second snapshot) caught | 89.7% | 88.9% |
No clear win: more data of the same kind has reached a plateau for these model sizes. v6 stays live.
The next real gains need different information (see the improvement list), not more of the same rows.

### UI (9 Dec)
- The score now shows how stage 2 built it, in log-odds: "start +0.5, address text −0.1 (barely changes the risk),
  site popularity −2.5 (lowers it)" for swedbank.lt; "+3.9 address text" for sites.google.com/…swedbank-login.
- All model files (incl. popularity and stage 2) start downloading at page load, not at the first scan.

## Hardening, honesty and a learned brand feature (9 Dec, before the freeze)
**Security of the service itself.**
- `/api/check` (deep check) already refused private addresses, but only with a hand-written IPv4/IPv6 check that missed
  hex IPv4-mapped IPv6 (`::ffff:7f00:1`), NAT64 and several reserved ranges, and it re-resolved DNS inside `fetch`, so a
  host could pass the check and then resolve to an internal address (DNS rebinding). Now: `net.BlockList` with all
  special ranges, and redirects are followed with `http(s).request` + a connect-time DNS lookup that refuses private
  addresses. Rate-limit memory is pruned. Tests: `scn/tests/check.test.js` (localhost, 169.254.169.254 metadata, ::1,
  mapped addresses, bad schemes, credentials in URL).
- Headers: HSTS, X-Frame-Options, COOP/CORP, `object-src 'none'`, `upgrade-insecure-requests` (CSP was already strict).
- Privacy text was wrong: it said "Links are never opened", but the automatic deep check sends the link to the server.
  Now a short note explains exactly what leaves the phone.

**"Wrong result?" button.** Sends only the hostname, score, verdict, model version and the answer (no path, no IP) to
`/api/feedback`, which stores it in Upstash Redis when the Vercel project has the keys (free tier; the user adds them).
Without keys the answer stays on the phone. `scripts/pull_feedback.py` downloads the answers for the next training round.

**Label noise and error analysis** (`scripts/analyze_errors.py`, page `scn/errors.html`). Rules fixed before looking at
scores (gambling/adult words, 4+ digits in a row, domain no longer resolves, untrusted certificate) flag 1,124 of 5,264
"legitimate" holdout sites. They are 31% of the false alarms but 21% of correctly passed sites. Without them: false
alarms 5.2% → 4.6%, F1 0.877 → 0.884. So part of the errors are labels, but most false alarms are real model errors.
Misses: 806 "plain-looking names", 95 pages on popular platforms, 58 hacked old sites (age known only for ~1.2k domains).

**Deep check v2** (`scripts/collect_tls.py`, `scripts/train_deepcheck.py`). TLS facts for 13.8k hosts (handshake only).
Certificate facts (trusted, free CA, age) add nothing on top of stage 2 (AUC 0.958 → 0.958): dropped from the score.
Domain age still helps a little (AUC 0.886 → 0.898 on the 501 holdout domains with a known age). The fusion now starts
from the stage-2 score shown on screen (before, it started from the plain ensemble score: the numbers did not match).

**Brand imitation as a learned stage-2 feature** instead of the "lookalike = red" rule. Same tests as the Why panel
(homoglyph, brand name inside another domain, one-letter typo, brand with a different ending), Python twin in
`train_stage2.py`, JS in `infer.js`; parity test: 1,100 links, 0 flips, brand features identical.
Weights: brand_bad +0.74, brand_tld −1.13 (country versions like linkedin.biz are mostly real).
| | stage 2 (8 Dec) | + lookalike rule (live until today) | stage 2 + brand (learned, now live) |
|---|---|---|---|
| PhiUSIIL F1 | 0.747 | 0.750 | 0.748 |
| Fresh holdout F1 / false alarms | 0.876 / 5.5% | 0.876 / 5.6% | 0.875 / 5.4% |
| Real subdomains flagged | 2.4% | 3.3% | 2.4% |
| New phishing caught (later snapshots) | 90.6% | 90.7% | 90.3% |
| Unseen-brand lookalikes caught | 89.5% | **98.4%** | 93.4% |
The rule still wins on synthetic lookalikes. Kept only as a UI safety net: a lookalike never gets a green tick.

**Engineering.** GitHub Actions (`.github/workflows/ci.yml`): 14 web tests (security, QR parser incl. IBAN, JS = Python
parity) + Python core tests on every push. Browser weights stored with 4 significant digits (~float16): gzip
913 → 762 KB, no verdict changes. `scripts/rebuild_all.sh` rebuilds everything in order. `docs/MODEL_CARD.md`.
Experiment folders `model/v4..v7` and `docs/DEFENCE.md` are in `.gitignore`.

### Feedback storage live (9 Dec)
Vercel Storage → Upstash for Redis, **Free** plan (500k commands/month, 250 MB, no card), database `scn-feedback`,
region iad1 (same as the Vercel functions), connected to project scn (Production + Preview) → env `KV_REST_API_*`.
After a redeploy `/api/feedback` answers 202 and stores the answer. One self-test row (`model: "selftest"`) is
filtered out by `scripts/pull_feedback.py`. User answers are candidates for training, never trusted labels: they are
checked against feeds / domain age / popularity before use, and a new model ships only if it is not worse on the
fixed test sets (protection against data poisoning).

### Feedback abuse protection (9 Dec)
Can the model learn from the button? Not by itself, on purpose: otherwise a scammer could vote "safe" on their own
phishing site a thousand times (data poisoning). Three layers instead:
- Server: one answer per person per site per day (Redis SET NX), 30 per person per day, Origin check. A person = a
  daily-changing HMAC of the IP; the IP itself is never stored. Tested with an in-memory Redis (`feedback.test.js`).
- `scripts/curate_feedback.py`: accept / review / reject per site. "Phishing" needs a feed or a <30-day domain; "safe"
  needs Tranco top-100k and 3+ different people, and is rejected if a feed lists the host (exact host, so phishing on
  sites.google.com does not block google.com). Bursts (20+ a day) and disagreement (minority >= 25%) go to review.
  Checked on 7 made-up cases: popular site with 3 voters accepted, feed-listed site voted "safe" rejected, burst and
  disagreement sent to review, test-set domain rejected.
- `scripts/promotion_gate.py` + `reports/live_baseline.json`: `rebuild_all.sh` stops before export if the new model is
  worse than the live one on any fixed test set (checked: +5 points of subdomain false alarms -> not promoted).

### Repository housekeeping (9 Dec)
- Short README; repo description and website now point to SCN (https://scn.qntm.lt).
- Commit history rewritten to drop the AI co-author lines (files unchanged; backup bundle kept locally in data/backup).
- `main` is protected by a ruleset: no deletion, no force push, and a commit can reach `main` only after both CI jobs
  passed on it. Workflow: push to `v6`, wait for green CI, fast-forward `main`.

### Which parts earn their place (9 Dec)
Two questions had no measured answer: "is it just a popularity list?" and "do you need three models?".
`scripts/ablation_parts.py` rebuilds the whole pipeline without each part (live model untouched).
- No address model at all: PhiUSIIL AUC 0.51, 13% of later phishing caught. So no, it is not a popularity list.
  The same model gets AUC 0.84 on the fresh holdout: direct proof that the holdout flatters popularity (its safe
  sites come from Tranco). README and model card now give the PhiUSIIL numbers first.
- TF-IDF logistic regression is the strongest single model. Without the Transformer: PhiUSIIL F1 0.748 -> 0.737,
  subdomain false alarms 2.4% -> 2.9%. Without the CNN: no clear change. All three stay for now (model freeze).
- Negative weights: `brand_tld` is right (46 rows, 6.5% phishing); `abused_sub` is noise (9 rows) and should go.

### A fair test for false alarms, and what it showed (9 Dec)
- Removed `abused_sub` from stage 2 (noise: 9 rows). All metrics unchanged, promotion gate passed. Live as v6.14.
- Tried to drop the CNN: F1 the same, but false alarms go up (PhiUSIIL 4.0% -> 4.7%, Wikidata sites 5.9% -> 7.9%), so
  the gate says no. The earlier note "CNN: no clear change" was wrong: it looked at F1 only. CNN stays.
- New test set of safe sites that is NOT from Tranco: 12,600 official websites from Wikidata (18 kinds of
  organisations, 700 each, no domain from our data). Only 5% are in the popularity table.
- Result: stage 2 raises false alarms on these sites, 2.6% -> 5.9%. With the 2026 holdout phishing, the models alone
  are better than stage 2 (F1 0.877 vs 0.869). So the holdout really was flattering stage 2.
- Candidate fix: fit stage 2 on half of the Wikidata sites too (class balance kept by weights). False alarms 5.9% ->
  3.3% (Wikidata test half), 4.0% -> 2.1% (PhiUSIIL), 5.4% -> 4.2% (holdout); but real subdomains 2.4% -> 3.2%,
  which fails the gate. A third weighting was tried once and was worse; we stopped there, because tuning weights by
  looking at test sets is exactly what the holdout rule forbids. The candidate is reported, not promoted.
- The evidence section of the site now marks the fresh columns as optimistic and shows both tables.

### Page clean-up and the 18-second film (9 Dec)
- "How it works" now has the promo film next to the three steps. It is muted, loops, starts only when it is on
  screen and pauses when it leaves (IntersectionObserver); nothing is downloaded before that (`preload="none"`, poster
  image). 1.0 MB at 720p without the audio track. A pause button is there; with "reduce motion" it does not autoplay.
- "The model" section shows only the current model: three models, all together, + stage 2. The v3/v4/v5 history rows,
  the old calibration picture and stale texts ("60,000 hostnames", "built on the day of the defence") are gone; the
  history stays in this file. The five wrong examples moved to a link to the "Where it fails" page. v6.15.


### The presentation and five documented failures (9 Dec)
- Course template filled in: five slides (project, problem, models, results and five failures, live demo). The file
  is in `data/presentation/` (not in git).
- The two numbers on the results slide are F1 on the PhiUSIIL test: baseline 0.686, full model 0.748.
- The five failures are now from the same test set as the numbers, and are in the README. The first version used
  holdout examples (`google.it`, `web.archive.org`, `app.pandadoc.com`); they were correct but read as "PandaDoc is
  phishing", because the phishing was one page on an honest site.
- Wording fixed after review: the CNN is the best single model (F1 0.727; baseline 0.686; Transformer 0.664), but
  removing the baseline hurts the most (0.748 -> 0.721). So "the simple model is the strongest part" was not exact.
- The test set has 34,649 addresses on 29,638 different sites; no site is shared with training.

### After the defence: "Ask Claude", a second opinion (10 Dec)
- The defence was on 10 Dec; this is the first change after it. A new button under Deep check asks Claude
  (`claude-opus-5-5`, low effort) for its own verdict: phishing / safe / unsure, how sure, and one short reason.
- It is shown next to our result and is NOT mixed into our score, so the measured numbers (F1 0.748 etc.) still
  describe our model alone. Claude does not see our score, so its opinion is independent.
- What leaves our server: only the link without the part after "?" and "#"; e-mail addresses and long codes with digits
  in the path are masked. Nobody opens the page. In the prompt the link is marked as untrusted data, and the answer must
  match a fixed JSON schema (structured outputs), so text inside a QR code cannot make the page show anything else.
- First version masked every long word with dashes; the test caught that it also hid "secure-account-verification",
  which is exactly the kind of sign Claude should see. Now only strings with digits are masked.
- Cost guard: 5 a minute per IP, and with the Upstash store 20 a day per person, 300 a day in total
  (`AI_DAILY_LIMIT`), same link from a 24-hour cache. A monthly spend limit is set in the Claude Console.
- The key (`ANTHROPIC_API_KEY`) lives only in Vercel. ChatGPT was planned as a second opinion too but is left out
  for now; `api/ai.js` asks every provider in its list in parallel, so it can be added later.
- Files: `scn/api/ai.js`, `scn/package.json` (the SDK, pinned), `scn/tests/ai.test.js` (7 tests, fake client, no
  network, no cost).

### How good is Claude where our model is unsure? (10 Dec)
- Set: 3,626 random sites from the PhiUSIIL test set (one link per site), scored with the site's own code. Our model was
  in the yellow zone (score 0.3-0.7) on 695 of them (19%). 100 of those were sent to Claude with the exact prompt,
  schema and link clean-up of the site (`scripts/claude_contested.js`). 38 phishing, 62 safe. Cost about $1.
- Our model on these 100 at threshold 0.5: accuracy 0.60, F1 0.355 (13 false alarms, 27 misses). That is no better
  than saying "safe" every time (0.62). Expected: these are exactly the links it is unsure about, and the site shows
  them as yellow, not as a verdict.
- Claude said "unsure" on 51 of the 100. On the 49 where it decided it was right 46 times (94%): 36 safe and 10
  phishing correct, 1 false alarm (sow-fca.tokyo), 2 misses (plain-looking company homepages).
- So Claude does not see much more than our model in a bare site name: half the time it also cannot tell. But when it
  does commit, it is usually right, and its reasons are readable. That fits its place on the page: a second opinion,
  not a replacement for the score.
- Caveats: only 100 links; PhiUSIIL is public since 2024 and may be in Claude's training data (optimistic). Many
  phishing links in PhiUSIIL use plain http and the safe ones https://www., a dataset quirk Claude also picks up.
  Nothing was tuned on this result. Files: `reports/claude_contested.csv`, `reports/claude_contested.json`.
