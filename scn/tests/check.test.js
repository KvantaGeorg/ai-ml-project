'use strict';
// Security tests for the deep check API: it must never reach internal addresses.
const test = require('node:test');
const assert = require('node:assert');
const handler = require('../api/check.js');
const { isPrivate, safeLookup, headRequest } = handler.internals;

test('private and special addresses are blocked', () => {
  for (const ip of ['127.0.0.1', '10.1.2.3', '172.16.0.1', '192.168.1.1', '169.254.169.254', '100.64.0.1', '0.0.0.0',
    '198.18.0.1', '224.0.0.1', '::1', '::', 'fd00::1', 'fe80::1', '::ffff:127.0.0.1', '::ffff:7f00:1', '::ffff:a9fe:a9fe', '64:ff9b::7f00:1'])
    assert.ok(isPrivate(ip), ip);
  for (const ip of ['8.8.8.8', '1.1.1.1', '2606:4700:4700::1111']) assert.ok(!isPrivate(ip), ip);
});

test('connect-time lookup refuses localhost (DNS rebinding guard)', async () => {
  const err = await new Promise(r => safeLookup('localhost', {}, e => r(e)));
  assert.equal(err && err.code, 'EBLOCKED');
  await assert.rejects(headRequest('http://localhost/'), e => e.code === 'EBLOCKED');
});

function call(body, method = 'POST') {
  return new Promise(resolve => {
    const res = { code: 200, headers: {}, setHeader(k, v) { this.headers[k] = v; }, status(c) { this.code = c; return this; },
      json(j) { resolve({ code: this.code, body: j }); } };
    handler({ method, headers: { 'x-forwarded-for': 'test-' + Math.random() }, body }, res);
  });
}

test('bad input is rejected', async () => {
  assert.equal((await call({ url: 'ftp://example.com' })).code, 400);
  assert.equal((await call({ url: 'https://user:pass@example.com' })).code, 400);
  assert.equal((await call({ url: 'not a url' })).code, 400);
  assert.equal((await call({}, 'GET')).code, 405);
});

test('internal targets are reported, not fetched', async () => {
  for (const url of ['http://127.0.0.1/', 'http://[::1]/', 'http://169.254.169.254/latest/meta-data/']) {
    const r = await call({ url });
    const dnsItem = r.body.checks.find(c => c.id === 'dns');
    assert.ok(dnsItem && /private/.test(dnsItem.detail), url);
    assert.ok(!r.body.checks.some(c => c.id === 'redirects'), url);
  }
});
