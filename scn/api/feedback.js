'use strict';
/*
 * "Wrong result?" answers from users: CANDIDATE labels for the next model (never used for training without review,
 * see scripts/curate_feedback.py).
 * Data minimisation: only the hostname (no path, no query), the score, the verdict, the model version, the user's
 * answer, the day and a voter id. No IP address, no cookies.
 * Voter id = HMAC(IP + day) with a server secret, cut to 10 hex characters: it changes every day and cannot be turned
 * back into an IP. It is only used to count DIFFERENT people per site.
 * Abuse limits (a person = an IP, per day): one answer per site, 30 answers in total, 20 per minute per server
 * instance; requests from other sites (Origin header) are refused.
 * Storage: Upstash Redis (Vercel Storage -> scn-feedback) via KV_REST_API_URL / KV_REST_API_TOKEN
 * (or UPSTASH_REDIS_REST_URL / UPSTASH_REDIS_REST_TOKEN). Without them: 503 and the page keeps the answer on the phone.
 */
const crypto = require('node:crypto');
const HOST = /^(?=.{1,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z0-9-]{2,63}$/;
const ORIGIN = /^https:\/\/(scn\.qntm\.lt|scn-[a-z0-9-]+\.vercel\.app|scn-tau\.vercel\.app)$|^http:\/\/localhost(:\d+)?$/;
const KEY = 'scn:feedback', DAY_LIMIT = 30;
const hits = new Map();

function clean(b) {
  const host = String(b.host || '').toLowerCase().replace(/^www\./, '');
  if (!HOST.test(host)) return null;
  if (!['safe', 'phishing'].includes(b.label)) return null;
  const score = b.score == null ? null : Number(b.score);
  if (score != null && !(score >= 0 && score <= 1)) return null;
  return { host, label: b.label, score: score == null ? null : Math.round(score * 1000) / 1000,
    verdict: ['red', 'amber', 'green'].includes(b.verdict) ? b.verdict : null,
    model: String(b.model || '').slice(0, 16).replace(/[^\w.-]/g, ''), day: new Date().toISOString().slice(0, 10) };
}

const hmac = (secret, s) => crypto.createHmac('sha256', secret).update(s).digest('hex');

function config() {
  const url = process.env.UPSTASH_REDIS_REST_URL || process.env.KV_REST_API_URL;
  const token = process.env.UPSTASH_REDIS_REST_TOKEN || process.env.KV_REST_API_TOKEN;
  return url && token ? { url: url.replace(/\/$/, ''), token, secret: process.env.FEEDBACK_SECRET || token } : null;
}

async function redis(cfg, commands) {
  const r = await fetch(cfg.url + '/pipeline', { method: 'POST', signal: AbortSignal.timeout(4000),
    headers: { Authorization: 'Bearer ' + cfg.token, 'Content-Type': 'application/json' }, body: JSON.stringify(commands) });
  if (!r.ok) throw new Error('store ' + r.status);
  return (await r.json()).map(x => x.result);
}

module.exports = async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });
  const origin = req.headers.origin;
  if (origin && !ORIGIN.test(origin)) return res.status(403).json({ error: 'Answers are accepted only from the SCN page.' });
  const ip = (req.headers['x-forwarded-for'] || '').split(',')[0].trim() || 'unknown';
  const now = Date.now(), recent = (hits.get(ip) || []).filter(t => now - t < 60e3);
  if (recent.length >= 20) return res.status(429).json({ error: 'Too many answers. Wait a minute.' });
  hits.set(ip, [...recent, now]);
  if (hits.size > 5000) for (const [k, v] of hits) if (now - v.at(-1) > 60e3) hits.delete(k);
  let item;
  try { item = clean(typeof req.body === 'string' ? JSON.parse(req.body) : req.body || {}); } catch { item = null; }
  if (!item) return res.status(400).json({ error: 'Send {"host": "example.com", "label": "safe" | "phishing"}' });
  const cfg = config();
  if (!cfg) return res.status(503).json({ error: 'Feedback storage is not configured on this deployment.' });
  try {
    const voter = hmac(cfg.secret, ip + '|' + item.day).slice(0, 10);
    // one answer per person per site per day (SET NX), and at most DAY_LIMIT answers per person per day (INCR)
    const [fresh, count] = await redis(cfg, [
      ['SET', `scn:fb:v:${hmac(cfg.secret, voter + '|' + item.host).slice(0, 24)}`, '1', 'NX', 'EX', 90000],
      ['INCR', `scn:fb:d:${voter}`], ['EXPIRE', `scn:fb:d:${voter}`, 90000]]);
    if (count > DAY_LIMIT) return res.status(429).json({ error: 'Daily limit reached. Thank you for helping!' });
    if (fresh !== 'OK') return res.status(200).json({ ok: true, duplicate: true });  // already counted: not stored again
    await redis(cfg, [['LPUSH', KEY, JSON.stringify({ ...item, voter })], ['LTRIM', KEY, 0, 49999]]);
    return res.status(202).json({ ok: true });
  } catch { return res.status(502).json({ error: 'Could not store the answer.' }); }
};
module.exports.clean = clean;
