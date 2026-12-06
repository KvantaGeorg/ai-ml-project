'use strict';
/* In-browser port of src/preprocessing.py + src/predict.py. Nothing is fetched except the model files. */
const SCN = (() => {
  const MAX_BYTES = 256;
  const PRIVATE = ['github.io','vercel.app','netlify.app','herokuapp.com','blogspot.com','web.app','firebaseapp.com',
    'pages.dev','workers.dev','azurewebsites.net','cloudfront.net','appspot.com','wixsite.com','weebly.com','000webhostapp.com',
    'glitch.me','repl.co','onrender.com','ngrok.io','ngrok-free.app','sharepoint.com','godaddysites.com','webflow.io'];
  const SECOND = new Set(['co','com','org','net','ac','gov','edu','or','ne','go','gob','mil','nic']);
  const enc = new TextEncoder();
  let models = null;

  function registrable(host) {
    for (const s of PRIVATE) if (host === s || host.endsWith('.' + s)) {
      const rest = host.slice(0, -s.length - 1).split('.').filter(Boolean);
      return rest.length ? rest.pop() + '.' + s : host;
    }
    const p = host.split('.');
    if (p.length >= 3 && p[p.length - 1].length === 2 && SECOND.has(p[p.length - 2])) return p.slice(-3).join('.');
    return p.slice(-2).join('.');
  }

  function parse(raw) {
    let value = String(raw).trim();
    if (!value || value.length > 8192 || /[\s\x00-\x1f\x7f]/.test(value)) throw new Error('Enter one URL without spaces or control characters.');
    if (!value.includes('://')) value = 'https://' + value;
    let u;
    try { u = new URL(value); } catch { throw new Error('Only HTTP and HTTPS web addresses are supported.'); }
    const scheme = u.protocol.slice(0, -1).toLowerCase();
    if (!['http', 'https'].includes(scheme) || !u.hostname) throw new Error('Only HTTP and HTTPS web addresses are supported.');
    if (u.username || u.password || /^[a-z]+:\/\/[^\/?#]*@/i.test(value)) throw new Error('URLs containing embedded credentials are not supported.');
    let host = u.hostname.toLowerCase();
    const v6 = host.startsWith('[');
    if (v6) host = host.slice(1, -1);
    const isIP = v6 || /^\d{1,3}(\.\d{1,3}){3}$/.test(host);
    let domain = host;
    if (!isIP) {
      if (!host.includes('.') || !/^[a-z0-9.-]+$/.test(host)) throw new Error('Enter a valid public-style hostname.');
      if (host.split('.').some(x => !x || x.length > 63 || x.startsWith('-') || x.endsWith('-'))) throw new Error('Invalid hostname.');
      domain = registrable(host);
    }
    // Keep an explicitly written port, as Python's urlsplit does.
    const authority = value.match(/^[a-z][a-z0-9+.-]*:\/\/([^\/?#]*)/i)[1];
    const portMatch = authority.match(/:(\d+)$/);
    let netloc = v6 ? '[' + host + ']' : host;
    if (portMatch) netloc += ':' + Number(portMatch[1]);
    const rest = value.replace(/^[a-z][a-z0-9+.-]*:\/\/[^\/?#]*/i, '');
    const url = scheme + '://' + netloc + rest;
    return { url, host, domain, is_ip: isIP, netloc, too_long: enc.encode(url).length > MAX_BYTES };
  }

  const modelText = netloc => netloc.startsWith('www.') ? netloc.slice(4) : netloc;

  function cnnScore(text, w) {
    const L = MAX_BYTES, bytes = enc.encode(text).slice(0, L);
    const E = w['embedding.weight'], D = E[0].length;
    const x = Array.from({ length: D }, () => new Float32Array(L));
    for (let t = 0; t < L; t++) { const row = E[t < bytes.length ? bytes[t] + 1 : 0]; for (let d = 0; d < D; d++) x[d][t] = row[d]; }
    const conv = (inp, W, B, len) => W.map((ker, o) => {
      const out = new Float32Array(len);
      for (let t = 0; t < len; t++) {
        let s = B[o];
        for (let i = 0; i < ker.length; i++) { const k = ker[i], ch = inp[i]; for (let j = 0; j < 5; j++) { const p = t + j - 2; if (p >= 0 && p < len) s += k[j] * ch[p]; } }
        out[t] = s > 0 ? s : 0;
      }
      return out;
    });
    const h1 = conv(x, w['features.0.weight'], w['features.0.bias'], L);
    const pooled = h1.map(c => { const o = new Float32Array(L / 2); for (let t = 0; t < L / 2; t++) o[t] = Math.max(c[2 * t], c[2 * t + 1]); return o; });
    const h2 = conv(pooled, w['features.3.weight'], w['features.3.bias'], L / 2);
    const g = h2.map(c => Math.max(...c));
    const dense = (v, W, B, relu) => W.map((row, o) => { let s = B[o]; for (let i = 0; i < v.length; i++) s += row[i] * v[i]; return relu && s < 0 ? 0 : s; });
    return dense(dense(g, w['classifier.1.weight'], w['classifier.1.bias'], true), w['classifier.4.weight'], w['classifier.4.bias'], false)[0];
  }

  // erf (Abramowitz & Stegun 7.1.26, |error| < 1.5e-7) for exact-GELU parity with PyTorch
  function erf(x) { const s = Math.sign(x); x = Math.abs(x); const t = 1 / (1 + .3275911 * x);
    return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - .284496736) * t + .254829592) * t * Math.exp(-x * x)); }
  const gelu = x => .5 * x * (1 + erf(x / Math.SQRT2));
  const linear = (v, W, B) => W.map((row, o) => { let s = B[o]; for (let i = 0; i < v.length; i++) s += row[i] * v[i]; return s; });
  function layerNorm(v, g, b) { const n = v.length; let m = 0; for (const x of v) m += x; m /= n; let q = 0; for (const x of v) q += (x - m) ** 2;
    const d = Math.sqrt(q / n + 1e-5); return v.map((x, i) => (x - m) / d * g[i] + b[i]); }

  function transformerLogit(text, w) {
    const bytes = enc.encode(text).slice(0, 64), L = Math.max(1, bytes.length), D = w['emb.weight'][0].length, H = 4, hd = D / H;
    // Padding positions are masked out of attention and pooling, so only real bytes need computing.
    let z = Array.from({ length: L }, (_, t) => w['emb.weight'][t < bytes.length ? bytes[t] + 1 : 0].map((e, d) => e + w.pos[t][d]));
    for (let b = 0; w[`blocks.${b}.qkv.weight`]; b++) {
      const P = k => w[`blocks.${b}.${k}`];
      const qkv = z.map(x => linear(layerNorm(x, P('ln1.weight'), P('ln1.bias')), P('qkv.weight'), P('qkv.bias')));
      const y = z.map(() => new Array(D).fill(0));
      for (let h = 0; h < H; h++) for (let i = 0; i < L; i++) {
        const sc = new Array(L); let mx = -Infinity;
        for (let j = 0; j < L; j++) { let s = 0; for (let k = 0; k < hd; k++) s += qkv[i][h * hd + k] * qkv[j][D + h * hd + k]; sc[j] = s / Math.sqrt(hd); if (sc[j] > mx) mx = sc[j]; }
        let tot = 0; for (let j = 0; j < L; j++) { sc[j] = Math.exp(sc[j] - mx); tot += sc[j]; }
        for (let j = 0; j < L; j++) { const a = sc[j] / tot; for (let k = 0; k < hd; k++) y[i][h * hd + k] += a * qkv[j][2 * D + h * hd + k]; }
      }
      z = z.map((x, i) => { const o = linear(y[i], P('out.weight'), P('out.bias')); return x.map((v, d) => v + o[d]); });
      z = z.map(x => { const f = linear(linear(layerNorm(x, P('ln2.weight'), P('ln2.bias')), P('ff1.weight'), P('ff1.bias')).map(gelu), P('ff2.weight'), P('ff2.bias')); return x.map((v, d) => v + f[d]); });
    }
    const pooled = new Array(D).fill(0);
    for (const x of z) { const n = layerNorm(x, w['ln.weight'], w['ln.bias']); for (let d = 0; d < D; d++) pooled[d] += n[d] / L; }
    return linear(pooled, w['head.weight'], w['head.bias'])[0];
  }

  function baselineScore(text, b) {
    const chars = Array.from(text.replace(/\s\s+/g, ' ')), counts = new Map();
    for (let n = b.ngram[0]; n <= Math.min(b.ngram[1], chars.length); n++)
      for (let i = 0; i + n <= chars.length; i++) { const g = chars.slice(i, i + n).join(''); if (b.grams[g]) counts.set(g, (counts.get(g) || 0) + 1); }
    let dot = 0, norm = 0;
    for (const [g, tf] of counts) { const [idf, coef] = b.grams[g], v = (1 + Math.log(tf)) * idf; dot += v * coef; norm += v * v; }
    return b.intercept + (norm ? dot / Math.sqrt(norm) : 0);
  }

  const sigmoid = z => 1 / (1 + Math.exp(-z));
  function scoreText(text, m) {
    const l = [cnnScore(text, m.cnn), transformerLogit(text, m.tf), baselineScore(text, m.base)];
    const e = m.ens.intercept + l.reduce((s, x, i) => s + x * m.ens.coef[i], 0);
    return { cnn: sigmoid(l[0]), transformer: sigmoid(l[1]), baseline: sigmoid(l[2]), ensemble: sigmoid(e), logit: e };
  }

  // Occlusion explanation: remove one character at a time and see how the ensemble log-odds move.
  // Log-odds (not probability) so the effect is still visible when the score is close to 0 or 1.
  // Positive = this character pushed the score toward phishing.
  function explain(text, m, base) {
    const chars = Array.from(text);
    return chars.map((c, i) => ({ char: c, effect: base - scoreText(chars.slice(0, i).concat(chars.slice(i + 1)).join(''), m).logit }));
  }

  async function load() {
    if (!models) models = Promise.all(['cnn', 'baseline', 'transformer', 'ensemble'].map(n => fetch(`model/${n}.json`).then(r => { if (!r.ok) throw new Error('Model failed to load.'); return r.json(); })))
      .then(([cnn, base, tf, ens]) => ({ cnn, base, tf, ens }));
    return models;
  }

  // Known popular domains (Tranco top 10k, link shorteners removed). A product rule in front of the models:
  // hostname models flag bare brand domains (google.com) because brand names fill phishing hostnames.
  let allow = null;
  function loadAllow() {
    if (!allow) allow = fetch('model/allowlist.json').then(r => r.ok ? r.json() : { domains: [] })
      .then(j => new Set(j.domains)).catch(() => new Set());
    return allow;
  }

  // A link that carries another full address: google.com/url?q=…, vk.com/away.php?to=…, google.nl/amp/host/…
  // Phishing often hides behind such redirects on trusted domains, so the destination is what gets scored.
  function embeddedTarget(url) {
    let u; try { u = new URL(url); } catch { return null; }
    const pick = s => { const m = /https?:\/\/[^\s"'<>&#]+/i.exec(s); return m ? m[0] : null; };
    for (const v of u.searchParams.values()) { const t = pick(v); if (t) return t; }
    const amp = /^\/amp\/(?:s\/)?([a-z0-9-]+(?:\.[a-z0-9-]+)+(?:\/.*)?)$/i.exec(u.pathname);
    if (amp) return 'https://' + amp[1];
    let tail = u.pathname + u.hash; try { tail = decodeURIComponent(tail); } catch {}
    return pick(tail.slice(1));
  }

  async function predict(raw, depth = 0) {
    const info = parse(raw);
    if (info.too_long) throw new Error('This URL exceeds the 256-byte model limit. No prediction was made.');
    const [m, known] = await Promise.all([load(), loadAllow()]);
    const text = modelText(info.netloc), s = scoreText(text, m);
    const target = depth === 0 ? embeddedTarget(info.url) : null;
    let redirect = null;
    if (target) { try { redirect = await predict(target, 1); } catch (e) { redirect = { url: target, error: e.message }; } }
    const u = new URL(info.url), bare = !info.is_ip && text === info.domain;
    const isKnown = bare && !target && known.has(info.domain);
    return { url: info.url, host: info.host, domain: info.domain, is_ip: info.is_ip, too_long: false, model_text: text,
      cnn_score: s.cnn, transformer_score: s.transformer, baseline_score: s.baseline, ensemble_score: s.ensemble,
      known: isKnown ? ((u.pathname === '/' && !u.search) ? 'known' : 'known_path') : null, redirect,
      explanation: explain(text, m, s.logit) };
  }
  return { parse, predict, load, embeddedTarget };
})();
if (typeof module !== 'undefined') module.exports = SCN;
