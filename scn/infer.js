'use strict';
/* In-browser port of src/preprocessing.py + src/predict.py. Nothing is fetched except the model files. */
const SCN = (() => {
  const MAX_BYTES = 256;
  const PRIVATE = ['github.io','vercel.app','netlify.app','herokuapp.com','blogspot.com','web.app','firebaseapp.com',
    'pages.dev','workers.dev','azurewebsites.net','cloudfront.net','appspot.com','wixsite.com','weebly.com','000webhostapp.com',
    'glitch.me','repl.co','onrender.com','ngrok.io','ngrok-free.app','sharepoint.com','godaddysites.com','webflow.io'];
  const SECOND = new Set(['co','com','org','net','ac','gov','edu','or','ne','go','gob','mil','nic']);
  const enc = new TextEncoder();
  const V = 'v6.15'; // bump on every model/data change: model files are cached for an hour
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
    if (!models) models = Promise.all(['cnn', 'baseline', 'transformer', 'ensemble'].map(n => fetch(`model/${n}.json?v=${V}`).then(r => { if (!r.ok) throw new Error('Model failed to load.'); return r.json(); })))
      .then(([cnn, base, tf, ens]) => ({ cnn, base, tf, ens }));
    return models;
  }

  // Stage 2: a learned second model (scripts/train_stage2.py) that replaced the hand-written known-domain rules.
  // Inputs: the address score (z) plus how popular the registrable domain is (Tranco rank), whether the host is a
  // subdomain of it, and whether phishing was seen on subdomains of it in training data. It learned that a popular
  // bare domain is safer, but a subdomain of a popular platform (sites.google.com, *.wix.com) is riskier.
  let popP = null;
  function loadPop() {
    if (!popP) popP = Promise.all(['popularity', 'stage2'].map(n => fetch(`model/${n}.json?v=${V}`).then(r => r.ok ? r.json() : null)))
      .then(([p, m]) => {
        if (!p || !m) return null;
        const rank = new Map(p.top.map((d, i) => [d, i + 1]));
        for (const [d, r] of Object.entries(p.extra)) rank.set(d, r);
        return { rank, abused: new Set(p.abused), cap: p.cap_rank, m, pyPublic: p.py_public || [], pyPrivate: new Set(p.py_private || []) };
      }).catch(() => null);
    return popP;
  }
  // Brand features for stage 2: the same tests as the "Why" lookalike signal, but without the known-domain exemption,
  // as numbers the model weighs (scripts/train_stage2.py brand_features is the Python twin; keep them identical).
  function brandFeatures(host, domain, S) {
    if (!S) return [0, 0];
    const suffix = domain.split('.').slice(1).join('.');
    const own = suffix && host.endsWith('.' + suffix) ? host.slice(0, -suffix.length - 1) : host.split('.').slice(0, -1).join('.');
    const tokens = own.split(/[.-]/).filter(t => t.length >= 3), sld = domain.split('.')[0];
    for (const [b, official] of Object.entries(S.brands)) {
      if (domain === official) continue;
      for (const t of tokens) {
        if (t === b && sld === b) return [0, 1];
        if (b.length >= 4 && t !== b && unHomo(t) === b) return [1, 0];
        const hit = GENERIC.has(b) ? (t === b && Object.keys(S.words).some(w => w.length >= 4 && host.includes(w))) : (t === b || (b.length >= 5 && t.includes(b)));
        if (hit) return [1, 0];
        if (GENERIC.has(b)) continue;
        if (b.length >= 6 && t.length >= 5 && osa(t, b) === 1 && (t.length >= b.length || t[0] === b[0])) return [1, 0];
      }
    }
    return [0, 0];
  }

  function stage2(z, info, text, P, S) {
    if (!P) return null;
    const host = text.replace(/:\d+$/, ''), pp = P.pyPublic.find(s => info.domain === s || info.domain.endsWith('.' + s));
    if (pp) info = { ...info, domain: pp };  // same registrable domain as in training (Python PSL snapshot)
    else if (!info.is_ip) {  // and the private suffixes our short JS list lacks (dynamic DNS, cloud): longest match wins
      const L = host.split('.');
      for (let i = 1; i < L.length - 1; i++) if (P.pyPrivate.has(L.slice(i).join('.'))) { info = { ...info, domain: L.slice(i - 1).join('.') }; break; }
    }
    const r = info.is_ip ? null : P.rank.get(info.domain) || null;
    const pop = r ? Math.min(1, Math.max(0, 1 - Math.log10(r) / Math.log10(P.cap))) : 0, sub = !info.is_ip && host !== info.domain ? 1 : 0;
    const [brand_bad, brand_tld] = info.is_ip ? [0, 0] : brandFeatures(host, info.domain, S);
    const x = { z, ranked: r ? 1 : 0, pop_bare: pop * (1 - sub), pop_sub: pop * sub, abused_sub: (P.abused.has(info.domain) ? 1 : 0) * sub, z_x_pop: z * pop, brand_bad, brand_tld };
    const parts = P.m.features.map((f, i) => P.m.coef[i] * x[f]);
    const total = P.m.intercept + parts.reduce((a, b) => a + b, 0);
    // effect of everything except the plain address score: how much popularity/platform moved the log-odds
    const part = f => P.m.features.includes(f) ? parts[P.m.features.indexOf(f)] : 0, brandPart = part('brand_bad') + part('brand_tld');
    const context = parts.reduce((a, b) => a + b, 0) - parts[P.m.features.indexOf('z')] - brandPart;
    return { score: sigmoid(total), fit: P.m.fit_phishing_share, rank: r, sub: !!sub, abused: !!x.abused_sub, brand: brand_bad ? 'bad' : brand_tld ? 'tld' : null, brandPart, context, text: parts[P.m.features.indexOf('z')], base: P.m.intercept, domain: info.domain };
  }

  // Known popular domains (Tranco top 10k + popular .lt domains, link shorteners removed). A product rule in front of the models:
  // hostname models flag bare brand domains (google.com) because brand names fill phishing hostnames.
  let allow = null;
  function loadAllow() {
    if (!allow) allow = fetch('model/allowlist.json?v=' + V).then(r => r.ok ? r.json() : { domains: [] })
      .then(j => { const s = new Set([...j.domains, ...(j.regional || [])]); s.regional = new Set(j.regional || []); s.noSub = new Set(j.no_subdomain_trust || []); return s; }).catch(() => new Set());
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

  // ---- "Why" panel: human-readable signals with numbers from the training data (scn/model/signals.json).
  // They explain the address; they do not change the model score.
  let sigData = null;
  function loadSignals() {
    if (!sigData) sigData = fetch('model/signals.json?v=' + V).then(r => r.ok ? r.json() : null).catch(() => null);
    return sigData;
  }
  const HOMO = [['rn', 'm'], ['vv', 'w'], ['0', 'o'], ['1', 'l'], ['3', 'e'], ['5', 's'], ['4', 'a'], ['7', 't'], ['8', 'b'], ['9', 'g']];
  const unHomo = t => HOMO.reduce((s, [a, b]) => s.split(a).join(b), t);
  function osa(a, b) { // optimal string alignment distance (Levenshtein + adjacent swaps)
    if (Math.abs(a.length - b.length) > 1) return 9;
    const d = Array.from({ length: a.length + 1 }, (_, i) => [i, ...Array(b.length).fill(0)]);
    for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++) {
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
      if (i > 1 && j > 1 && a[i - 1] === b[j - 2] && a[i - 2] === b[j - 1]) d[i][j] = Math.min(d[i][j], d[i - 2][j - 2] + 1);
    }
    return d[a.length][b.length];
  }
  const fmt = x => x < .001 ? '<0.1%' : (x * 100).toFixed(x < .1 ? 1 : 0) + '%';
  const ratio = r => r.legit < 1e-4 ? 'seen only in phishing hosts' : `${Math.min(99, Math.round(r.phish / r.legit))}× more common in phishing`;

  // Brands that are also ordinary words: flagged only as homoglyphs or next to a phishing word (theledger.com is a newspaper).
  const GENERIC = new Set(['apple','chase','steam','kraken','wise','booking','zoom','ledger','stripe','discord','blockchain',
    'messenger','telegram','outlook','uber','ing','seb','bolt','wolt','disney','adobe']);
  function lookalike(info, host, known, S) {
    // Only the part the owner chose: strip the public suffix (com, co.uk, and platform suffixes like github.io from the
    // Public Suffix List), so alice.github.io is not "using the brand github".
    const suffix = info.domain.split('.').slice(1).join('.');
    const own = suffix && host.endsWith('.' + suffix) ? host.slice(0, -suffix.length - 1) : host.split('.').slice(0, -1).join('.');
    const tokens = own.split(/[.-]/).filter(t => t.length >= 3);
    const sld = info.domain.split('.')[0];
    for (const [b, official] of Object.entries(S.brands)) {
      if (info.domain === official || (known.has(info.domain) && sld.includes(b))) continue;
      for (const t of tokens) {
        if (t === b && sld === b)
          return { level: 'warn', title: `Brand name with a different ending: ${info.domain}`,
            detail: `The main site is ${official}. Companies often own country versions too, but attackers also register them. Check before you log in.` };
        if (b.length >= 4 && t !== b && unHomo(t) === b)
          return { level: 'bad', title: `Looks like ${official}: “${t}” imitates “${b}”`,
            detail: 'Characters are swapped for lookalikes (for example 1 for l, 0 for o, rn for m). People read it as the brand, the browser does not.' };
        const brandHit = GENERIC.has(b) ? (t === b && Object.keys(S.words).some(w => w.length >= 4 && host.includes(w))) : (t === b || (b.length >= 5 && t.includes(b)));
        if (brandHit)
          return { level: 'bad', title: `Uses the brand name “${b}” in someone else’s domain`,
            detail: `The real site is ${official}. This address belongs to ${info.domain}. Brand names in unrelated domains are a classic phishing trick.` };
        if (GENERIC.has(b)) continue;
        if (b.length >= 6 && t.length >= 5 && osa(t, b) === 1 && (t.length >= b.length || t[0] === b[0]))
          return { level: 'bad', title: `One character away from ${official}: “${t}”`,
            detail: 'A one-letter typo of a well-known brand. Typosquatting domains are registered to catch people who misread or mistype.' };
      }
    }
    return null;
  }

  function signals(info, text, known, isKnown, S, score) {
    if (!S) return [];
    const out = [], host = text.replace(/:\d+$/, ''), F = S.features;
    if (info.is_ip) out.push({ level: 'bad', title: 'The address is a raw IP number', detail: 'Real services almost always use a domain name.' });
    const look = info.is_ip ? null : lookalike(info, host, known, S);
    if (look) out.push(look);
    if (isKnown && host !== info.domain) out.push({ level: 'good', title: `Part of ${info.domain}, a known popular domain`, detail: `Subdomains are run by the domain owner, and we have never seen phishing on a subdomain of ${info.domain} in our phishing data.` });
    else if (isKnown) out.push({ level: 'good', title: 'Known popular domain', detail: known.regional && known.regional.has(info.domain) ? `${info.domain} is a popular Lithuanian domain (Tranco top 300,000 or a checked list of Lithuanian services).` : `${info.domain} is in the Tranco top 10,000 most visited domains.` });
    else if (!info.is_ip && known.has(info.domain) && host !== info.domain) out.push({ level: 'good', title: `Part of ${info.domain}, a known popular domain`, detail: `But ${info.domain} lets users publish their own pages or files under it, and phishing has been seen on its subdomains, so the models still decide.` });
    const tld = host.split('.').pop(), T = S.tlds[tld];
    if (T && T.phishing_share >= .75) out.push({ level: 'warn', title: `Top-level domain .${tld}`, detail: `${fmt(T.phishing_share)} of .${tld} hosts in our training data were phishing (${T.n.toLocaleString('en')} hosts). Cheap domains are popular with attackers.` });
    else if (T && T.phishing_share <= .2) out.push({ level: 'good', title: `Top-level domain .${tld}`, detail: `Only ${fmt(T.phishing_share)} of .${tld} hosts in our training data were phishing (${T.n.toLocaleString('en')} hosts).` });
    const own = Object.entries(S.brands).find(([b, o]) => info.domain === o || (known.has(info.domain) && info.domain.split('.')[0].includes(b)));
    const words = Object.keys(S.words).filter(w => host.includes(w) && !(own && own[0].includes(w)) && !(known.has(info.domain) && info.domain.includes(w)));
    if (words.length) { const w = words.sort((a, b) => S.words[b].phish / Math.max(S.words[b].legit, 1e-4) - S.words[a].phish / Math.max(S.words[a].legit, 1e-4))[0];
      out.push({ level: 'warn', title: `Phishing vocabulary: ${words.join(', ')}`, detail: `“${w}” is ${ratio(S.words[w])} in our training data. Words like these push you to act fast.` }); }
    const plat = S.platforms.find(p => host === p || host.endsWith('.' + p));
    if (plat && host !== plat) out.push({ level: 'warn', title: `Hosted on a free platform (${plat})`, detail: `Anyone can create a site there in minutes. ${fmt(F.platform.phish)} of phishing hosts vs ${fmt(F.platform.legit)} of legitimate hosts in our training data.` });
    if (host.includes('xn--')) out.push({ level: 'bad', title: 'Internationalised (punycode) name', detail: 'Can hide letters from other alphabets that look identical to Latin ones.' });
    const hy = (host.match(/-/g) || []).length;
    if (hy >= 2) out.push({ level: 'warn', title: `${hy} hyphens in the name`, detail: `${fmt(F.hyphens2.phish)} of phishing vs ${fmt(F.hyphens2.legit)} of legitimate hosts have 2 or more.` });
    if (/\d/.test(info.domain.split('.')[0]) && !look) out.push({ level: 'warn', title: 'Digits in the domain name', detail: `${fmt(F.digits_in_name.phish)} of phishing vs ${fmt(F.digits_in_name.legit)} of legitimate domains.` });
    if (host.length > 30) out.push({ level: 'warn', title: `Long hostname (${host.length} characters)`, detail: `${fmt(F.long_host.phish)} of phishing vs ${fmt(F.long_host.legit)} of legitimate hosts are longer than 30.` });
    const depth = info.is_ip ? 0 : host.split('.').length - info.domain.split('.').length;
    if (depth >= 2) out.push({ level: 'warn', title: `${depth} levels of subdomains`, detail: 'Deep subdomains can push the real domain out of view on a phone screen.' });
    if (!out.length && score < .5 && host.length <= 20) out.push({ level: 'good', title: 'Short, plain name', detail: 'No lookalikes, risky words, hyphens or digits.' });
    const order = { bad: 0, warn: 1, good: 2 };
    return out.sort((a, b) => order[a.level] - order[b.level]).slice(0, 6);
  }

  function popularitySignal(st, info) {
    info = { ...info, domain: st.domain };
    const R = st.rank ? `#${st.rank.toLocaleString('en')} in the Tranco list of most visited sites` : '';
    if (!st.rank) return [];
    if (st.sub && (st.context > .3 || st.abused)) return [{ level: 'warn', title: `Subdomain of a big platform (${info.domain})`, detail: `${info.domain} is ${R}, but phishing is often published on subdomains of big platforms${st.abused ? ', and we have seen it on this one' : ''}. ${st.context > 0 ? 'The learned model raises the risk.' : 'The site is popular, but that does not make this page safe.'}` }];
    if (st.context < -.3) return [{ level: 'good', title: st.sub ? `Part of ${info.domain}, a popular site` : 'Popular site', detail: `${info.domain} is ${R}. The learned model lowers the risk for that.` }];
    return [{ level: 'good', title: `${info.domain} is ranked`, detail: `${R}. Here that barely changes the risk.` }];
  }

  async function predict(raw, depth = 0) {
    const info = parse(raw);
    if (info.too_long) throw new Error('This URL exceeds the 256-byte model limit. No prediction was made.');
    const [m, known, S, P] = await Promise.all([load(), loadAllow(), loadSignals(), loadPop()]);
    const text = modelText(info.netloc), s = scoreText(text, m);
    const target = depth === 0 ? embeddedTarget(info.url) : null;
    let redirect = null;
    if (target) { try { redirect = await predict(target, 1); } catch (e) { redirect = { url: target, error: e.message }; } }
    const u = new URL(info.url), bare = !info.is_ip && text === info.domain, st = stage2(s.logit, info, text, P, S);
    // Subdomain trust: only for known domains where no phishing was ever seen on a subdomain (no_subdomain_trust).
    const sub = !info.is_ip && !bare && !target && known.has(info.domain) && !(known.noSub && known.noSub.has(info.domain));
    const isKnown = (bare && !target && known.has(info.domain)) || sub;
    return { url: info.url, host: info.host, domain: info.domain, is_ip: info.is_ip, too_long: false, model_text: text,
      cnn_score: s.cnn, transformer_score: s.transformer, baseline_score: s.baseline, ensemble_score: s.ensemble,
      known: isKnown ? (sub ? 'known_sub' : (u.pathname === '/' && !u.search) ? 'known' : 'known_path') : null, redirect,
      stage2: st, stage2_score: st ? st.score : null,
      signals: st ? popularitySignal(st, info).concat(signals(info, text, known, false, S, s.ensemble).filter(x => !/known popular domain/.test(x.title))).slice(0, 6) : signals(info, text, known, isKnown, S, s.ensemble),
      explanation: explain(text, m, s.logit) };
  }
  // start every download at page load, not at the first scan
  const warm = () => Promise.all([load(), loadAllow(), loadSignals(), loadPop()]);
  return { parse, predict, load, warm, embeddedTarget, version: V };
})();
if (typeof module !== 'undefined') module.exports = SCN;
