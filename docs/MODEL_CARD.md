# SCN model card

SCN reads the link inside a QR code and estimates how likely it is to be phishing, before the user opens it.
Live at scn.qntm.lt. Student ML project, December 2026.

## What the model is

| Part | What it reads | Where it runs |
|---|---|---|
| Byte CNN, byte Transformer (2 layers, 64-dim), TF-IDF character n-gram logistic regression | the hostname only (`login.example.com`), max 256 bytes | browser |
| Calibrated stacking ensemble (logistic regression on the three logits) | the three model scores | browser |
| **Learned stage 2** (logistic regression, 7 features) | ensemble logit, Tranco popularity of the registrable domain (bare domain / subdomain), brand imitation (homoglyph, brand name in another domain, one-letter typo, brand with a different ending) | browser |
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

**Which parts earn their place** (`scripts/ablation_parts.py`, `reports/ablation_parts.json`; each row is the whole
pipeline rebuilt without that part):

| Pipeline | PhiUSIIL F1 | Holdout F1 | False alarms, Wikidata sites | Subdomains flagged | Later phishing caught |
|---|---|---|---|---|---|
| All three models (live) | 0.748 | 0.875 | 5.9% | 2.4% | 90.3% |
| Without Transformer | 0.737 | 0.876 | 5.5% | 2.9% | 90.7% |
| Without CNN | 0.753 | 0.875 | 7.9% | 2.2% | 90.1% |
| Without TF-IDF logistic regression | 0.721 | 0.866 | 5.6% | 3.0% | 88.2% |
| TF-IDF logistic regression only | 0.726 | 0.873 | 8.6% | 3.0% | 90.3% |
| **No address model** (popularity + brand only) | 0.050 | 0.206 | 0.1% | 0.8% | 13.1% |

- The address models do the work: popularity alone is a coin flip on PhiUSIIL (AUC 0.51) and catches 13% of later phishing.
- The same row shows why the fresh holdout is **optimistic**: popularity alone reaches AUC 0.84 there, because its
  legitimate sites come from Tranco, the same list the popularity feature reads.
- The TF-IDF logistic regression is the strongest single part. The Transformer adds about 0.01 F1 on PhiUSIIL. The
  CNN does not change F1, but it lowers false alarms (PhiUSIIL 4.7% -> 4.0%, Wikidata sites 7.9% -> 5.9%): a pipeline
  without it fails the promotion gate, so all three stay.
- `abused_sub` was removed from stage 2 on 9 Dec: it fired on 9 fitting rows (none phishing) and on no row of the main
  test sets; every metric is unchanged without it. The negative weight of `brand_tld` (a brand name with another
  ending, usually a national site of the brand) is right: 46 fitting rows, 6.5% phishing.

**A fair check for false alarms: sites that are not from Tranco** (`scripts/collect_wikidata_legit.py`). 12,600
official websites from Wikidata (universities, museums, towns, companies, clubs...; chosen by editors, not by traffic;
5% are in our popularity table), no domain seen in our data; half is a test set.

| | Flagged on Wikidata sites | With 2026 holdout phishing: F1 / AUC |
|---|---|---|
| Models only (no stage 2) | 2.6% | 0.877 / 0.937 |
| Live stage 2 | 5.9% | 0.869 / 0.926 |
| Candidate: stage 2 also fitted on the other Wikidata half | 3.3% | 0.875 / 0.931 |

This is the weak side of stage 2: in its fitting data every fresh legitimate site came from Tranco, so "not in the
popularity table" looks suspicious to it, and small honest sites pay for it. Stage 2 still earns its place on real
subdomains (6.4% -> 2.4%) and unseen-brand lookalikes (86% -> 93%). The candidate fixes most of it and also lowers
false alarms on PhiUSIIL (4.0% -> 2.1%) and the holdout (5.4% -> 4.2%), but it flags more real subdomains (2.4% ->
3.2%), which fails the promotion gate by 0.3 points, and it catches slightly less later phishing (90.3% -> 89.4%).
It is not live (`python scripts/train_stage2.py --wiki`, `reports/stage2_ablation_wiki.json`).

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
