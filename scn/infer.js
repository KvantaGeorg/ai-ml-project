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
    const z = dense(dense(g, w['classifier.1.weight'], w['classifier.1.bias'], true), w['classifier.4.weight'], w['classifier.4.bias'], false)[0];
    return 1 / (1 + Math.exp(-z));
  }

  function baselineScore(text, b) {
    const chars = Array.from(text.replace(/\s\s+/g, ' ')), counts = new Map();
    for (let n = b.ngram[0]; n <= Math.min(b.ngram[1], chars.length); n++)
      for (let i = 0; i + n <= chars.length; i++) { const g = chars.slice(i, i + n).join(''); if (b.grams[g]) counts.set(g, (counts.get(g) || 0) + 1); }
    let dot = 0, norm = 0;
    for (const [g, tf] of counts) { const [idf, coef] = b.grams[g], v = (1 + Math.log(tf)) * idf; dot += v * coef; norm += v * v; }
    const z = b.intercept + (norm ? dot / Math.sqrt(norm) : 0);
    return 1 / (1 + Math.exp(-z));
  }

  async function load() {
    if (!models) models = Promise.all(['model/cnn.json', 'model/baseline.json'].map(p => fetch(p).then(r => { if (!r.ok) throw new Error('Model failed to load.'); return r.json(); })));
    return models;
  }

  async function predict(raw) {
    const info = parse(raw);
    if (info.too_long) throw new Error('This URL exceeds the 256-byte model limit. No prediction was made.');
    const [cnn, base] = await load(), text = modelText(info.netloc);
    return { url: info.url, host: info.host, domain: info.domain, is_ip: info.is_ip, too_long: false,
      cnn_score: cnnScore(text, cnn), baseline_score: baselineScore(text, base) };
  }
  return { parse, predict, load };
})();
if (typeof module !== 'undefined') module.exports = SCN;
