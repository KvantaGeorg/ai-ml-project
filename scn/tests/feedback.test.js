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
