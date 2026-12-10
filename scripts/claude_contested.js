'use strict';
/*
 * How good is Claude on the links where OUR model is unsure?
 * 1. Score a random sample of the PhiUSIIL test set with the same code as the site (scn/infer.js, v6 + stage 2).
 * 2. Keep the contested ones: our score between 0.3 and 0.7 (the yellow zone on the site).
 * 3. Ask Claude about each with the exact prompt, schema and link clean-up the site uses (scn/api/ai.js).
 * Usage: node scripts/claude_contested.js select [N_SAMPLE=4000] [N_PICK=100]   (free, local)
 *        node scripts/claude_contested.js ask                                    (calls Claude: about $0.01 a link)
 *        node scripts/claude_contested.js report
 * Credentials: `ant auth login` (or ANTHROPIC_API_KEY in your own shell). Nothing is stored in the repo.
 * Only the evaluation set (PhiUSIIL test) is used; nothing here changes the model or a threshold.
 */
const fs = require('fs'), path = require('path');
const ROOT = path.join(__dirname, '..');
const OUT = path.join(ROOT, 'reports', 'claude_contested.csv');
const SEED = 20261210;

function rng(seed) { let s = seed >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 2 ** 32); }
function readCsv(file) {
  const [head, ...rows] = fs.readFileSync(file, 'utf8').trim().split('\n');
  const keys = head.split(',');
  return rows.map(r => { const v = r.match(/("([^"]|"")*"|[^,]*)(,|$)/g).map(x => x.replace(/,$/, '').replace(/^"|"$/g, '').replace(/""/g, '"')); return Object.fromEntries(keys.map((k, i) => [k, v[i]])); });
}
const q = s => /[",\n]/.test(String(s)) ? '"' + String(s).replace(/"/g, '""') + '"' : String(s);
function writeCsv(file, rows) {
  const keys = Object.keys(rows[0]);
  fs.writeFileSync(file, [keys.join(','), ...rows.map(r => keys.map(k => q(r[k] ?? '')).join(','))].join('\n') + '\n');
}

async function select(nSample = 4000, nPick = 100) {
  global.fetch = async p => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(path.join(ROOT, 'scn', String(p).split('?')[0]))) });
  const SCN = require(path.join(ROOT, 'scn', 'infer.js'));
  const all = readCsv(path.join(ROOT, 'data', 'processed', 'test.csv')), r = rng(SEED);
  for (let i = all.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [all[i], all[j]] = [all[j], all[i]]; }
  const seenDomain = new Set(), contested = [];
  let scored = 0;
  for (const row of all.slice(0, nSample)) {
    if (seenDomain.has(row.domain)) continue;  // one link per site
    seenDomain.add(row.domain);
    let p;
    try { const x = await SCN.predict(row.url); p = x.stage2_score ?? x.ensemble_score; } catch { continue; }
    scored++;
    if (p >= 0.3 && p < 0.7) contested.push({ url: row.url, domain: row.domain, label: row.label, our_score: p.toFixed(4) });
  }
  const pick = contested.slice(0, nPick);
  writeCsv(OUT, pick.map(x => ({ ...x, claude_verdict: '', claude_confidence: '', claude_reason: '', claude_model: '' })));
  console.log(`scored ${scored} sites, ${contested.length} contested (${(100 * contested.length / scored).toFixed(1)}%), kept ${pick.length}: ` +
    `${pick.filter(x => x.label === '1').length} phishing, ${pick.filter(x => x.label === '0').length} safe -> ${path.relative(ROOT, OUT)}`);
}

async function ask() {
  const { askClaude, clean } = require(path.join(ROOT, 'scn', 'api', 'ai.js')).internals;
  const rows = readCsv(OUT), todo = rows.filter(r => !r.claude_verdict);
  console.log(`${todo.length} links to ask`);
  let done = 0;
  const work = async r => {
    try { const o = await askClaude(clean(r.url)); Object.assign(r, { claude_verdict: o.verdict, claude_confidence: o.confidence, claude_reason: o.reason, claude_model: o.model }); }
    catch (e) { r.claude_verdict = ''; r.claude_reason = 'ERROR ' + (e.status || '') + ' ' + String(e.message).slice(0, 80); }
    if (++done % 10 === 0) { writeCsv(OUT, rows); console.log(done); }
  };
  for (let i = 0; i < todo.length; i += 4) await Promise.all(todo.slice(i, i + 4).map(work));
  writeCsv(OUT, rows);
  report();
}

function report() {
  const rows = readCsv(OUT).filter(r => r.claude_verdict);
  const n = rows.length, P = rows.filter(r => r.label === '1').length;
  const m = pred => { let tp = 0, fp = 0, fn = 0, tn = 0; for (const r of rows) { const y = r.label === '1', yh = pred(r); if (yh && y) tp++; else if (yh) fp++; else if (y) fn++; else tn++; }
    return { accuracy: +((tp + tn) / n).toFixed(3), precision: +(tp / (tp + fp) || 0).toFixed(3), recall: +(tp / (tp + fn) || 0).toFixed(3),
      f1: +(2 * tp / (2 * tp + fp + fn) || 0).toFixed(3), false_alarms: fp, missed: fn }; };
  const decided = rows.filter(r => r.claude_verdict !== 'unsure');
  const res = {
    set: 'PhiUSIIL test, random sites where our score is 0.3-0.7 (yellow zone)', links: n, phishing: P, safe: n - P,
    ours_at_0_5: m(r => +r.our_score >= 0.5),
    claude_unsure_as_phishing: m(r => r.claude_verdict !== 'safe'),
    claude_unsure_as_safe: m(r => r.claude_verdict === 'phishing'),
    claude_unsure: rows.length - decided.length,
    claude_accuracy_when_decided: +(decided.filter(r => (r.claude_verdict === 'phishing') === (r.label === '1')).length / decided.length).toFixed(3),
    model: rows[0] && rows[0].claude_model
  };
  fs.writeFileSync(path.join(ROOT, 'reports', 'claude_contested.json'), JSON.stringify(res, null, 2) + '\n');
  console.log(JSON.stringify(res, null, 2));
}

const [cmd, a, b] = process.argv.slice(2);
({ select: () => select(+a || 4000, +b || 100), ask, report })[cmd]?.() ?? console.log('use: select | ask | report');
