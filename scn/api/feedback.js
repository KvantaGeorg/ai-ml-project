'use strict';
/*
 * "Wrong result?" answers from users: new labelled examples for the next model.
 * Data minimisation: only the hostname (no path, no query), the score, the verdict, the model version, the user's
 * answer and the day. No IP address, no cookies, no user id is stored.
 * Storage: an Upstash Redis list (free tier) when UPSTASH_REDIS_REST_URL / UPSTASH_REDIS_REST_TOKEN (or Vercel's
 * KV_REST_API_URL / KV_REST_API_TOKEN) are set in the Vercel project. Without them it answers 503 and the page keeps
 * the answer on the phone only. Read the list with scripts/pull_feedback.py.
 */
const HOST = /^(?=.{1,253}$)([a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.)+[a-z0-9-]{2,63}$/;
const hits = new Map();
const KEY = 'scn:feedback';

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

module.exports = async (req, res) => {
  res.setHeader('Cache-Control', 'no-store');
  if (req.method !== 'POST') return res.status(405).json({ error: 'POST only' });
  const ip = (req.headers['x-forwarded-for'] || '').split(',')[0].trim() || 'unknown';
  const now = Date.now(), recent = (hits.get(ip) || []).filter(t => now - t < 60e3);
  if (recent.length >= 20) return res.status(429).json({ error: 'Too many answers. Wait a minute.' });
  hits.set(ip, [...recent, now]);
  if (hits.size > 5000) for (const [k, v] of hits) if (now - v.at(-1) > 60e3) hits.delete(k);
  let item;
  try { item = clean(typeof req.body === 'string' ? JSON.parse(req.body) : req.body || {}); } catch { item = null; }
  if (!item) return res.status(400).json({ error: 'Send {"host": "example.com", "label": "safe" | "phishing"}' });
  const url = process.env.UPSTASH_REDIS_REST_URL || process.env.KV_REST_API_URL;
  const token = process.env.UPSTASH_REDIS_REST_TOKEN || process.env.KV_REST_API_TOKEN;
  if (!url || !token) return res.status(503).json({ error: 'Feedback storage is not configured on this deployment.' });
  try {
    const r = await fetch(url.replace(/\/$/, '') + '/pipeline', { method: 'POST', signal: AbortSignal.timeout(4000),
      headers: { Authorization: 'Bearer ' + token, 'Content-Type': 'application/json' },
      body: JSON.stringify([['LPUSH', KEY, JSON.stringify(item)], ['LTRIM', KEY, 0, 49999]]) });
    if (!r.ok) throw new Error('store ' + r.status);
    return res.status(202).json({ ok: true });
  } catch { return res.status(502).json({ error: 'Could not store the answer.' }); }
};
module.exports.clean = clean;
