'use strict';
(async () => {
  const E = await (await fetch('model/errors.json?v=v6.13')).json();
  const el = (t, txt, cls) => { const e = document.createElement(t); if (txt != null) e.textContent = txt; if (cls) e.className = cls; return e; };
  const card = (title, obj) => { const d = el('div', null, 'evidence-card'); d.append(el('strong', title));
    const ul = el('ul'); for (const [k, v] of Object.entries(obj)) ul.append(el('li', `${k}: ${v}`)); d.append(ul); return d; };
  document.getElementById('summary').append(card('Why false alarms happen', E.false_alarm_reasons), card('Why phishing is missed', E.miss_reasons));
  const n = E.label_noise, a = n.all_rows, b = n.without_suspect_legit_rows, pc = x => (x * 100).toFixed(1) + '%';
  document.getElementById('noise').textContent =
    `${n.suspect_rows} of ${n.legit_rows} "legitimate" test sites look suspicious by rules fixed before scoring (gambling or adult words, 4+ digits in a row, the domain no longer resolves, or an untrusted certificate). ` +
    `They make up ${pc(n.suspect_share_among_false_alarms)} of the false alarms but only ${pc(n.suspect_share_among_correctly_passed)} of the correctly passed sites. ` +
    `Without them: false alarms ${pc(a.false_alarms)} → ${pc(b.false_alarms)}, F1 ${a.f1} → ${b.f1}. Part of the "errors" are wrong labels, not model mistakes.`;
  const table = (id, rows) => { const t = document.getElementById(id);
    const h = el('tr'); for (const c of ['Address', 'Score', 'Text', 'Popularity', 'Likely reason']) h.append(el('th', c)); t.append(h);
    const f = x => (x >= 0 ? '+' : '−') + Math.abs(x).toFixed(1);
    for (const r of rows) { const tr = el('tr'); tr.append(el('td', r.host, 'host'), el('td', Math.round(r.score * 100) + '%'), el('td', f(r.text)), el('td', f(r.popularity)), el('td', r.why)); t.append(tr); } };
  table('fa', E.top_false_alarms.slice(0, 25)); table('miss', E.top_misses.slice(0, 25));
})();
