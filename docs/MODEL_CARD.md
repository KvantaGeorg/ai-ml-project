# SCN model card

SCN reads the link inside a QR code and estimates how likely it is to be phishing, before the user opens it.
Live at scn.qntm.lt. Student ML project, December 2026.

## What the model is

| Part | What it reads | Where it runs |
|---|---|---|
| Byte CNN, byte Transformer (2 layers, 64-dim), TF-IDF character n-gram logistic regression | the hostname only (`login.example.com`), max 256 bytes | browser |
| Calibrated stacking ensemble (logistic regression on the three logits) | the three model scores | browser |
| **Learned stage 2** (logistic regression, 8 features) | ensemble logit, Tranco popularity of the registrable domain (bare domain / subdomain), "phishing seen on subdomains of this domain", brand imitation (homoglyph, brand name in another domain, one-letter typo, brand with a different ending) | browser |
| Learned deep check (logistic regression) | stage-2 logit + domain age from RDAP | server (`/api/check`), only for short links, redirects and unsure scores, or on tap |

Non-link QR codes (Wi-Fi, SEPA/EPC payments with IBAN checksum, phone, SMS, e-mail, crypto, 2FA, contacts) are not
scored by the model; `scn/payload.js` shows what the code would do.

There are no hand-written allow/deny rules in the score. The former rules (known-domain allowlist, subdomain trust,
"lookalike = red") were replaced by learned features and measured against them (ablation below). One safety rule is
left in the interface: a link the lookalike check flags never gets a green tick (it can still be amber).

## Training data

- **PhiUSIIL** (2024, public dataset): 235k URLs, split train/val/test by registrable domain.
- **Fresh 2026 data** (downloaded 7 Dec 2026): PhishTank verified-online + OpenPhish (phishing), Tranco top-1M (legitimate),
  split by registrable domain into fresh_train / fresh_stack (calibration, stage 2) / holdout (never used for any choice).
- **Legitimate subdomains**: 40k hosts from the Tranco list with subdomains (only sites in the top 200k, human-facing names).
- **Synthetic lookalikes** of brands (training brands and a separate set of unseen brands for testing).
- All sets are deduplicated by registrable domain; no domain is in training and test.

## Results (threshold 0.5)

| Test set | Result |
|---|---|
| Fresh holdout (10.7k sites, 2026, never used for choices) | F1 0.875, ROC AUC 0.959, recall 82%, false alarms 5.4% |
| ... without legitimate rows that look like junk (see label noise) | F1 0.884, false alarms 4.6% |
| PhiUSIIL test (34.6k, 2024) | F1 0.748, ROC AUC 0.874, recall 63%, false alarms 4.0% |
| Real legitimate subdomains (7.9k, unseen sites) | 2.4% flagged |
| Phishing reported after the training data was frozen (679 domains, two later feed snapshots) | 90.3% caught |
| Lookalikes of brands never seen in training | 93% caught; official brand domains: 2% flagged |

**Real-life rate.** In the tests about half the links are phishing; among links people actually scan it is far fewer.
The page shifts the score to an assumed 3% (prior shift, checked by re-weighting the holdout: ECE 0.002). At 3%
prevalence and these error rates, roughly 1 in 3 red verdicts is real phishing and about 50 in 1,000 scans of safe
links get a warning. That is why the page says "check the address" for amber and red, not "this is phishing".

**Ablation: rules vs. learning** (`reports/stage2_ablation.json`). The learned stage 2 matches or beats the hand rules
on every set except one: the "lookalike = red" rule catches more synthetic lookalikes (98% vs 93%), at the cost of
more false alarms on real subdomains (3.3% vs 2.4%).

**What did not help** (kept as results): HTTPS certificate facts (trusted?, free CA?, age) added nothing on top of
stage 2 (AUC 0.958 → 0.958); more training data of the same kind (v7) gave no clear gain; Tranco "hard negatives"
were mostly spam sites, so they were not used.

## Known limits

- It reads the hostname only. A phishing page on a hacked old site or on a big platform (sites.google.com, forms on
  popular hosts) looks normal to it: these are most of the misses (`scn/errors.html`).
- "Plain-looking names" with nothing suspicious in them are the largest group of misses.
- Popularity comes from Tranco, which measures traffic, not safety: some popular domains are spam or gambling.
- Labels come from public feeds and Tranco: both are noisy. About 1 in 5 "legitimate" test sites looks suspicious by
  simple rules, and these are over-represented among the false alarms.
- Trained mostly on English/Latin-script hosts. Lithuanian sites are covered through popularity (Tranco .lt) but there
  is no Lithuanian-specific phishing test set yet.
- Real QR photos (blur, light, damaged codes) are not part of the evaluation yet.
- A sticker placed over a real QR code cannot be detected from the code itself.

## Not suitable for

- Blocking traffic automatically (it is a warning, false alarms are ~5%).
- Judging the content of a page, files or e-mails.
- Proving that a site is safe: green means "no warning signs in the address".

## Privacy

The models run in the browser. The deep check sends only the link to the server, which reads headers only, never the
page; the link and IP are not stored. "Wrong result?" answers store only the hostname, score, verdict, model version,
answer, day and a daily-changing voter id (an HMAC of the IP that cannot be turned back into it; no IP, no path).

## User feedback and data poisoning

Answers are candidates, never labels. Three layers:
1. **Collection** (`scn/api/feedback.js`): one answer per person per site per day, 30 answers per person per day,
   only from the SCN page (Origin check).
2. **Review** (`scripts/curate_feedback.py`): "phishing" is accepted only with independent confirmation (phishing feed
   or a domain younger than 30 days); "safe", the direction an attacker would use, only for Tranco top-100k sites with
   at least 3 different people, and it is rejected when a feed lists the site. Bursts and disagreements go to a person.
   Each accepted site adds one training row; nothing from feedback enters a test set.
3. **Promotion gate** (`scripts/promotion_gate.py`): a retrained model replaces the live one only if it is not worse on
   any fixed test set (holdout, PhiUSIIL, subdomains, later phishing, lookalikes).

## Reproduce

`bash scripts/rebuild_all.sh` (needs the raw data in `data/raw`, which is not in git), `pip install -r requirements-lock.txt`.
Tests: `node --test scn/tests/*.test.js` and `pytest tests/test_core.py tests/test_server.py` (also run in GitHub Actions).
