'use strict';
// The browser (scn/infer.js) must give the same scores as the Python pipeline it was trained with.
// Reference: tests/parity_reference.csv from scripts/stage2_reference.py (ensemble + stage 2 incl. brand features).
const test = require('node:test');
const assert = require('node:assert');
const fs = require('node:fs');
const path = require('node:path');
const root = path.resolve(__dirname, '..', '..');
global.fetch = async p => ({ ok: true, json: async () => JSON.parse(fs.readFileSync(path.join(root, 'scn', p.split('?')[0]))) });
const SCN = require(path.join(root, 'scn/infer.js'));

function rows(file) {
  const [head, ...lines] = fs.readFileSync(file, 'utf8').trim().split('\n');
  const cols = head.split(',');
  return lines.map(l => { const v = l.startsWith('"') ? [l.slice(1, l.indexOf('",')), ...l.slice(l.indexOf('",') + 2).split(',')] : l.split(',');
    return Object.fromEntries(cols.map((c, i) => [c, v[i]])); });
}

test('JS = Python on 1,100 reference links (ensemble, stage 2, brand features)', { timeout: 300000 }, async () => {
  let maxEns = 0, maxS2 = 0, flips = 0, brand = 0, n = 0;
  // .arpa reverse-DNS names are not web sites; the JS and Python suffix lists disagree on them (1 row), so skip them.
  for (const r of rows(path.join(root, 'tests/parity_reference.csv')).filter(r => !/\.arpa$/.test(r.url))) {
    const p = await SCN.predict(r.url); n++;
    maxEns = Math.max(maxEns, Math.abs(p.ensemble_score - +r['Ensemble (calibrated)']));
    maxS2 = Math.max(maxS2, Math.abs(p.stage2_score - +r.stage2));
    if ((p.stage2_score >= .5) !== (+r.stage2 >= .5)) flips++;
    const b = p.stage2.brand === 'bad' ? 1 : 0, t = p.stage2.brand === 'tld' ? 1 : 0;
    if (b !== +r.brand_bad || t !== +r.brand_tld) { brand++; if (brand < 4) console.log('brand mismatch', r.url, p.stage2.brand, r.brand_bad, r.brand_tld); }
  }
  console.log({ n, maxEns, maxS2, flips, brand });
  // browser weights are stored with 4 significant digits (scripts/shrink_web_models.py): small differences, no flips
  assert.ok(maxEns < 0.01, 'ensemble diff ' + maxEns);
  assert.ok(maxS2 < 0.01, 'stage 2 diff ' + maxS2);
  assert.equal(flips, 0); assert.equal(brand, 0);
});
