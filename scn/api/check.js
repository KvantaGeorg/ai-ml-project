'use strict';
/*
 * Deep check: signals the hostname model cannot see. Runs only when the user taps "Deep check".
 *  - Phishing feeds: OpenPhish public feed, PhishTank checkurl, Google Safe Browsing (if GSB_API_KEY is set)
 *  - Domain age from RDAP (the modern WHOIS)
 *  - TLS certificate: valid? issuer? how new?
 *  - Redirect chain: where the link really ends up (headers only, body never read, max 5 hops)
 * Safety: only http/https on ports 80/443, every hop must resolve to a public IP (no internal hosts),
 * short timeouts, no cookies, no JavaScript is ever run.
 */
const dns = require('node:dns').promises;
const net = require('node:net');
const tls = require('node:tls');
const http = require('node:http');
const https = require('node:https');

const UA = 'SCN-deep-check/1.0 (student ML project; header-only check)';
const T = 4000;
let feedCache = { at: 0, urls: new Set(), hosts: new Set() };
const hits = new Map();

// Every address that is not plain public internet. BlockList also matches IPv4-mapped IPv6 (::ffff:7f00:1).
const BLOCKED = new net.BlockList();
for (const [a, p] of [['0.0.0.0', 8], ['10.0.0.0', 8], ['100.64.0.0', 10], ['127.0.0.0', 8], ['169.254.0.0', 16], ['172.16.0.0', 12],
  ['192.0.0.0', 24], ['192.0.2.0', 24], ['192.88.99.0', 24], ['192.168.0.0', 16], ['198.18.0.0', 15], ['198.51.100.0', 24],
  ['203.0.113.0', 24], ['224.0.0.0', 3]]) BLOCKED.addSubnet(a, p, 'ipv4');
for (const [a, p] of [['::', 128], ['::1', 128], ['64:ff9b::', 96], ['64:ff9b:1::', 48], ['100::', 64], ['2001::', 23], ['2001:db8::', 32],
  ['2002::', 16], ['fc00::', 7], ['fe80::', 10], ['fec0::', 10], ['ff00::', 8]]) BLOCKED.addSubnet(a, p, 'ipv6');
const isPrivate = ip => BLOCKED.check(ip, net.isIPv6(ip) ? 'ipv6' : 'ipv4');

async function publicAddress(host) {
  const list = net.isIP(host) ? [{ address: host }] : await dns.lookup(host, { all: true });
  if (!list.length) throw new Error('Hostname does not resolve');
  if (list.some(r => isPrivate(r.address))) throw new Error('Resolves to a private address; not checked');
  return list[0].address;
}

// DNS lookup used by the redirect requests: the address is checked at connect time, so a host cannot pass the check
// above and then re-resolve to an internal address (DNS rebinding).
function safeLookup(host, opts, cb) {
  dns.lookup(host, { all: true }).then(list => {
    if (!list.length || list.some(r => isPrivate(r.address))) return cb(Object.assign(new Error('private address'), { code: 'EBLOCKED' }));
    if (opts && opts.all) return cb(null, list);
    cb(null, list[0].address, list[0].family);
  }, cb);
}

// Headers-only GET: no body is read, no cookies, connect-time address check, hard timeout.
function headRequest(url) {
  return new Promise((resolve, reject) => {
    const u = new URL(url);
    const req = (u.protocol === 'https:' ? https : http).request(u, { method: 'GET', lookup: safeLookup, timeout: T,
      headers: { 'User-Agent': UA, Accept: 'text/html' } }, r => { resolve({ status: r.statusCode, location: r.headers.location }); r.destroy(); });
    req.on('timeout', () => req.destroy(new Error('timeout')));
    req.on('error', reject);
    req.end();
  });
}

function registrable(host) {
  const plat = PRIVATE.find(s => host === s || host.endsWith('.' + s));
  if (plat) { const rest = host.slice(0, -plat.length - 1).split('.').filter(Boolean); return rest.length ? rest.pop() + '.' + plat : host; }
  const p = host.split('.');
  const second = new Set(['co', 'com', 'org', 'net', 'ac', 'gov', 'edu']);
  return p.length >= 3 && p.at(-1).length === 2 && second.has(p.at(-2)) ? p.slice(-3).join('.') : p.slice(-2).join('.');
}

const withTimeout = (ms) => AbortSignal.timeout(ms);
const item = (id, label, status, detail, extra = {}) => ({ id, label, status, detail, ...extra });

async function feeds(url, host) {
  if (Date.now() - feedCache.at > 3600e3) {
    try {
      const r = await fetch('https://raw.githubusercontent.com/openphish/public_feed/refs/heads/main/feed.txt', { signal: withTimeout(T) });
      const lines = (await r.text()).split('\n').map(s => s.trim()).filter(Boolean);
      feedCache = { at: Date.now(), urls: new Set(lines), hosts: new Set(lines.map(l => { try { return new URL(l).hostname; } catch { return ''; } })) };
    } catch { /* keep old cache */ }
  }
  const out = [];
  if (!feedCache.at) out.push(item('openphish', 'OpenPhish feed', 'unknown', 'Feed unavailable right now.'));
  else if (feedCache.urls.has(url) || feedCache.hosts.has(host)) out.push(item('openphish', 'OpenPhish feed', 'bad', 'This host is in the live OpenPhish phishing feed.'));
  else out.push(item('openphish', 'OpenPhish feed', 'ok', `Not among ${feedCache.urls.size} URLs in today's feed.`));

  try {
    const body = new URLSearchParams({ url, format: 'json' });
    const r = await fetch('https://checkurl.phishtank.com/checkurl/', { method: 'POST', body, headers: { 'User-Agent': 'phishtank/scn-student-project' }, signal: withTimeout(T) });
    const j = await r.json();
    const res = j.results || {};
    if (res.in_database && res.verified && res.valid) out.push(item('phishtank', 'PhishTank', 'bad', 'Verified phishing in PhishTank.'));
    else if (res.in_database && !res.verified) out.push(item('phishtank', 'PhishTank', 'unknown', 'Someone reported this URL; PhishTank has not confirmed it.'));
    else out.push(item('phishtank', 'PhishTank', 'ok', 'Not a verified phish in PhishTank.'));
  } catch { out.push(item('phishtank', 'PhishTank', 'unknown', 'PhishTank did not answer.')); }

  const key = process.env.GSB_API_KEY;
  if (!key) out.push(item('safebrowsing', 'Google Safe Browsing', 'unknown', 'Not configured on this deployment.'));
  else try {
    const r = await fetch('https://safebrowsing.googleapis.com/v4/threatMatches:find?key=' + encodeURIComponent(key), {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, signal: withTimeout(T),
      body: JSON.stringify({ client: { clientId: 'scn-student', clientVersion: '1.0' }, threatInfo: {
        threatTypes: ['MALWARE', 'SOCIAL_ENGINEERING', 'UNWANTED_SOFTWARE', 'POTENTIALLY_HARMFUL_APPLICATION'],
        platformTypes: ['ANY_PLATFORM'], threatEntryTypes: ['URL'], threatEntries: [{ url }] } }) });
    const j = await r.json();
    out.push(j.matches?.length ? item('safebrowsing', 'Google Safe Browsing', 'bad', 'Flagged: ' + [...new Set(j.matches.map(m => m.threatType))].join(', '))
      : item('safebrowsing', 'Google Safe Browsing', 'ok', 'No match.'));
  } catch { out.push(item('safebrowsing', 'Google Safe Browsing', 'unknown', 'Safe Browsing did not answer.')); }
  return out;
}

const PRIVATE = ['github.io','vercel.app','netlify.app','herokuapp.com','blogspot.com','web.app','firebaseapp.com',
  'pages.dev','workers.dev','azurewebsites.net','cloudfront.net','appspot.com','wixsite.com','weebly.com','000webhostapp.com',
  'glitch.me','repl.co','onrender.com','ngrok.io','ngrok-free.app','sharepoint.com','godaddysites.com','webflow.io','r2.dev',
  'firebasestorage.googleapis.com','storage.googleapis.com','blob.core.windows.net','s3.amazonaws.com','framer.app','wordpress.com'];
let bootstrap = null;
async function rdapBase(tld) {
  if (!bootstrap) {
    const r = await fetch('https://data.iana.org/rdap/dns.json', { signal: withTimeout(T) });
    bootstrap = (await r.json()).services;
  }
  const s = bootstrap.find(([tlds]) => tlds.includes(tld));
  return s ? s[1][0].replace(/\/?$/, '/') : null;
}

async function domainAge(host) {
  if (net.isIP(host)) return item('age', 'Domain age', 'warn', 'The link uses a raw IP address, not a domain name.');
  const platform = PRIVATE.find(s => host === s || host.endsWith('.' + s));
  if (platform) return item('age', 'Domain age', 'warn', `Hosted on the shared platform ${platform}: anyone can create a page there in minutes, so the domain's age says nothing about this page.`);
  const domain = registrable(host);
  try {
    const base = await rdapBase(domain.split('.').pop());
    if (!base) return item('age', 'Domain age', 'unknown', `.${domain.split('.').pop()} has no public RDAP service.`);
    const r = await fetch(base + 'domain/' + encodeURIComponent(domain), { headers: { Accept: 'application/rdap+json', 'User-Agent': UA }, signal: withTimeout(T + 2000) });
    if (r.status === 404) return item('age', 'Domain age', 'warn', `${domain} is not registered according to RDAP.`);
    const j = await r.json();
    const ev = (j.events || []).find(e => e.eventAction === 'registration');
    if (!ev) return item('age', 'Domain age', 'unknown', `The registry for ${domain} does not publish a registration date.`);
    const days = Math.floor((Date.now() - Date.parse(ev.eventDate)) / 864e5);
    const status = days < 30 ? 'bad' : days < 180 ? 'warn' : 'ok';
    const text = days < 365 ? `${days} days ago` : `${(days / 365).toFixed(1)} years ago`;
    return item('age', 'Domain age', status, `${domain} was registered ${text} (${ev.eventDate.slice(0, 10)}).`, { days });
  } catch { return item('age', 'Domain age', 'unknown', 'RDAP lookup failed.'); }
}

function certificate(host, ip) {
  return new Promise(resolve => {
    const done = v => { try { sock.destroy(); } catch {} resolve(v); };
    const sock = tls.connect({ host: ip, port: 443, servername: net.isIP(host) ? undefined : host, rejectUnauthorized: false, timeout: T }, () => {
      const c = sock.getPeerCertificate();
      if (!c || !c.valid_from) return done(item('tls', 'HTTPS certificate', 'bad', 'No certificate presented.'));
      const age = Math.floor((Date.now() - Date.parse(c.valid_from)) / 864e5);
      const issuer = c.issuer?.O || c.issuer?.CN || 'unknown issuer';
      if (!sock.authorized) return done(item('tls', 'HTTPS certificate', 'bad', `Not trusted (${sock.authorizationError}). Issuer: ${issuer}.`));
      const status = age < 7 ? 'warn' : 'ok';
      done(item('tls', 'HTTPS certificate', status, `Valid, issued by ${issuer} ${age} days ago, expires ${new Date(c.valid_to).toISOString().slice(0, 10)}.`, { issuer, days: age }));
    });
    sock.on('timeout', () => done(item('tls', 'HTTPS certificate', 'unknown', 'No HTTPS answer on port 443.')));
    sock.on('error', e => done(item('tls', 'HTTPS certificate', 'warn', 'No HTTPS: ' + (e.code || e.message) + '.')));
  });
}

async function redirects(start) {
  const chain = [];
  let url = start;
  for (let hop = 0; hop < 6; hop++) {
    const u = new URL(url);
    if (!['http:', 'https:'].includes(u.protocol) || (u.port && !['80', '443'].includes(u.port))) {
      chain.push({ url, note: 'stopped: unusual scheme or port' }); break;
    }
    try { await publicAddress(u.hostname); } catch (e) { chain.push({ url, note: e.message }); break; }
    let r;
    try {
      r = await headRequest(url);
    } catch (e) { chain.push({ url, note: e.code === 'EBLOCKED' ? 'stopped: private address' : 'no answer' }); break; }
    chain.push({ url, status: r.status });
    const loc = r.location;
    if (r.status >= 300 && r.status < 400 && loc) url = new URL(loc, url).href; else break;
  }
  const hosts = [...new Set(chain.map(c => { try { return new URL(c.url).hostname; } catch { return ''; } }))];
  const finalHost = hosts.at(-1);
  const crossSite = hosts.length > 1 && registrable(finalHost) !== registrable(hosts[0]);
  const status = chain.length > 4 ? 'bad' : crossSite ? 'warn' : 'ok';
  const detail = chain.length === 1 ? 'No redirect.' : `${chain.length - 1} redirect(s), ends at ${finalHost}${crossSite ? ' (a different site)' : ''}.`;
  return item('redirects', 'Redirect chain', status, detail, { chain, final_host: finalHost });
}

module.exports = async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });
  // Rate limit per client (per server instance): 10 checks a minute. The IP is kept in memory for 60 s only, never logged.
  const ip = (req.headers['x-forwarded-for'] || '').split(',')[0].trim() || 'unknown';
  const now = Date.now(), recent = (hits.get(ip) || []).filter(t => now - t < 60e3);
  if (recent.length >= 10) return res.status(429).json({ error: 'Too many checks. Wait a minute.' });
  hits.set(ip, [...recent, now]);
  if (hits.size > 5000) for (const [k, v] of hits) if (now - v.at(-1) > 60e3) hits.delete(k);
  let url;
  try {
    const body = typeof req.body === 'string' ? JSON.parse(req.body) : req.body || {};
    const u = new URL(String(body.url || '').trim());
    if (!['http:', 'https:'].includes(u.protocol) || u.username || u.password || u.href.length > 2048) throw 0;
    url = u.href;
  } catch { return res.status(400).json({ error: 'Send {"url": "https://..."}' }); }
  const host = new URL(url).hostname.replace(/^\[|\]$/g, '');
  let address;
  try { address = await publicAddress(host); }
  catch (e) {
    const [f, a] = await Promise.all([feeds(url, host), domainAge(host)]);
    return res.status(200).json({ url, host, checks: [...f, a, item('dns', 'Reachability', 'warn', e.message)] });
  }
  const [f, a, c, r] = await Promise.all([feeds(url, host), domainAge(host), certificate(host, address), redirects(url)]);
  res.status(200).json({ url, host, checks: [...f, a, c, r] });
};
module.exports.internals = { isPrivate, safeLookup, headRequest, registrable };
