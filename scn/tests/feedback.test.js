'use strict';
const test = require('node:test');
const assert = require('node:assert');
const { clean } = require('../api/feedback.js');

test('feedback keeps only the hostname and known fields', () => {
  const x = clean({ host: 'WWW.Example.LT', label: 'safe', score: 0.73456, verdict: 'red', model: 'v6.11', url: 'https://x/secret?token=1', ip: '1.2.3.4' });
  assert.deepEqual(Object.keys(x).sort(), ['day', 'host', 'label', 'model', 'score', 'verdict']);
  assert.equal(x.host, 'example.lt'); assert.equal(x.score, 0.735);
});

test('feedback rejects paths, junk and bad labels', () => {
  for (const b of [{ host: 'example.com/login', label: 'safe' }, { host: 'a b.com', label: 'safe' }, { host: 'example.com', label: 'maybe' },
    { host: 'example.com', label: 'safe', score: 7 }, { host: '', label: 'phishing' }]) assert.equal(clean(b), null, JSON.stringify(b));
});

// In-memory stand-in for the Upstash REST pipeline, to test the abuse limits without a network.
function fakeRedis() {
  const kv = new Map(), lists = new Map();
  const run = ([cmd, k, ...a]) => {
    if (cmd === 'SET') { if (a.includes('NX') && kv.has(k)) return null; kv.set(k, a[0]); return 'OK'; }
    if (cmd === 'INCR') { const v = (+kv.get(k) || 0) + 1; kv.set(k, v); return v; }
    if (cmd === 'EXPIRE') return 1;
    if (cmd === 'LPUSH') { const l = lists.get(k) || []; l.unshift(a[0]); lists.set(k, l); return l.length; }
    if (cmd === 'LTRIM') return 'OK';
  };
  global.fetch = async (url, o) => ({ ok: true, json: async () => JSON.parse(o.body).map(c => ({ result: run(c) })) });
  return lists;
}
function post(handler, body, ip = '1.2.3.4', origin = 'https://scn.qntm.lt') {
  return new Promise(resolve => {
    const res = { code: 200, setHeader() {}, status(c) { this.code = c; return this; }, json(j) { resolve({ code: this.code, body: j }); } };
    handler({ method: 'POST', headers: { 'x-forwarded-for': ip, origin }, body }, res);
  });
}

test('one answer per person per site, daily limit, other sites refused, no IP stored', async () => {
  process.env.KV_REST_API_URL = 'https://fake.upstash'; process.env.KV_REST_API_TOKEN = 'secret';
  delete require.cache[require.resolve('../api/feedback.js')];
  const h = require('../api/feedback.js'), lists = fakeRedis();
  assert.equal((await post(h, { host: 'a.com', label: 'safe' })).code, 202);
  const dup = await post(h, { host: 'a.com', label: 'phishing' });
  assert.equal(dup.code, 200); assert.equal(dup.body.duplicate, true);
  assert.equal((await post(h, { host: 'a.com', label: 'safe' }, '5.6.7.8')).code, 202);   // another person counts
  assert.equal((await post(h, { host: 'b.com', label: 'safe' }, '9.9.9.9', 'https://evil.example')).code, 403);
  const stored = lists.get('scn:feedback').map(JSON.parse);
  assert.equal(stored.length, 2);
  assert.notEqual(stored[0].voter, stored[1].voter);
  assert.ok(!JSON.stringify(stored).includes('1.2.3.4') && !JSON.stringify(stored).includes('5.6.7.8'));
  let last;  // daily limit: 30 answers per person (minute limit is 20 per instance, so use fresh instances)
  for (let i = 0; i < 31; i++) {
    delete require.cache[require.resolve('../api/feedback.js')];
    last = await post(require('../api/feedback.js'), { host: `site${i}.com`, label: 'safe' }, '7.7.7.7');
  }
  assert.equal(last.code, 429);
  delete process.env.KV_REST_API_URL; delete process.env.KV_REST_API_TOKEN;
});
