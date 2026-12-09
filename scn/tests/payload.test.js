'use strict';
// QR codes that are not web links: the parser must say exactly what the code does.
const test = require('node:test');
const assert = require('node:assert');
const P = require('../payload.js');

test('IBAN checksum (mod 97)', () => {
  assert.ok(P.ibanOk('LT121000011101001000'));
  assert.ok(P.ibanOk('DE89 3704 0044 0532 0130 00'));
  assert.ok(!P.ibanOk('LT121000011101001001'));
  assert.ok(!P.ibanOk('XX00'));
});

test('web links and bare domains go to the model, not the parser', () => {
  for (const s of ['https://example.com/a', 'http://x.lt', 'example.com']) assert.equal(P.classify(s), null, s);
});

test('SEPA payment (EPC "BCD") is recognised and the IBAN is checked', () => {
  const ok = P.classify('BCD\n002\n1\nSCT\n\nSome Shop\nLT121000011101001000\nEUR12.50\n\n\nInvoice 7');
  const bad = P.classify('BCD\n002\n1\nSCT\n\nSome Shop\nLT121000011101001001\nEUR12.50\n\n\nInvoice 7');
  assert.ok(ok && bad); assert.notEqual(ok.level, 'green'); assert.equal(bad.level, 'red');
  assert.ok(JSON.stringify(ok.fields).includes('12.50'));
});

test('Wi-Fi, phone, SMS, e-mail', () => {
  const w = P.classify('WIFI:T:WPA;S:Cafe Guest;P:secret123;;');
  assert.ok(w && JSON.stringify(w.fields).includes('Cafe Guest'));
  const open = P.classify('WIFI:T:nopass;S:Free WiFi;;');
  assert.ok(open && open.level !== 'green');
  assert.ok(P.classify('tel:+37060000000'));
  assert.ok(P.classify('SMSTO:+37060000000:hello'));
  assert.ok(P.classify('mailto:a@example.com?subject=hi'));
});

test('dangerous schemes are red', () => {
  for (const s of ['javascript:alert(1)', 'data:text/html,<b>x</b>', 'file:///etc/passwd', 'bitcoin:bc1qxyz?amount=1'])
    assert.equal(P.classify(s).level, 'red', s);
});

test('text with a link inside hands the link to the model', () => {
  const r = P.classify('Pay your parking fine here: https://parking-lt.example.com/pay now');
  assert.ok(r && r.url && r.url.startsWith('https://parking-lt.example.com'));
});

test('plain text is harmless', () => {
  assert.equal(P.classify('Table 12').level, 'green');
});
