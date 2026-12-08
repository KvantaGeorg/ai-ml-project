// QR codes that are not web links: Wi-Fi, phone, SMS, e-mail, SEPA payment (EPC "BCD"), crypto, 2FA setup, contacts.
// These are not scored by the models (they read web addresses). Instead we show exactly what the code will do and the
// scam that typically uses that type. Checks here are facts (IBAN checksum, open network), not predictions.
const SCNPayload = (() => {
  const field = (s, k) => { const m = new RegExp('(?:^|;)' + k + ':((?:\\\\.|[^;\\\\])*)', 'i').exec(s); return m ? m[1].replace(/\\(.)/g, '$1') : ''; };
  function ibanOk(iban) {
    const s = iban.replace(/\s+/g, '').toUpperCase();
    if (!/^[A-Z]{2}\d{2}[A-Z0-9]{10,30}$/.test(s)) return false;
    const r = (s.slice(4) + s.slice(0, 4)).replace(/[A-Z]/g, c => c.charCodeAt(0) - 55);
    let m = 0; for (const ch of r) m = (m * 10 + +ch) % 97;
    return m === 1;
  }
  function epc(lines) {  // EPC069-12 (SEPA credit transfer QR): BCD, version, charset, SCT, BIC, name, IBAN, amount, purpose, reference, text, info
    const [, , , , bic, name, iban, amount, , ref, text] = lines.map(l => (l || '').trim());
    const ok = ibanOk(iban || ''), amt = /^EUR\d/.test(amount || '') ? 'EUR ' + amount.slice(3) : (amount || 'not set (you type it)');
    const country = (iban || '').slice(0, 2).toUpperCase();
    return {
      type: 'SEPA bank transfer', level: ok ? 'amber' : 'red',
      title: ok ? 'Payment request. Check who gets the money' : 'Payment request with an invalid IBAN',
      detail: ok ? 'Fake payment QR stickers on parking meters, invoices and charity posters send money to the scammer. Compare the recipient name and IBAN with the bill or the official website before you confirm in your bank app. Bank transfers are hard to reverse.'
        : 'The IBAN checksum is wrong: this account number cannot exist. Do not pay; the code is damaged or fake.',
      fields: [['Recipient', name || '—'], ['IBAN', (iban || '—') + (iban ? (ok ? ` (checksum OK, ${country})` : ' (checksum WRONG)') : '')], ['BIC', bic || '—'], ['Amount', amt], ['Reference', ref || text || '—']]
    };
  }
  function classify(raw) {
    const s = String(raw).trim(), low = s.toLowerCase();
    if (/^https?:\/\//i.test(s) && !/\s/.test(s)) return null;                      // a normal web link: the models handle it
    if (!/\s/.test(s) && /^[a-z0-9.-]+\.[a-z]{2,}(?::\d+)?(?:[/?#]\S*)?$/i.test(s)) return null;  // bare domain
    if (/^bcd\r?\n/i.test(s)) return epc(s.split(/\r?\n/));
    if (low.startsWith('wifi:')) {
      const ssid = field(s.slice(5), 'S'), t = (field(s.slice(5), 'T') || 'nopass').toUpperCase(), hidden = /true/i.test(field(s.slice(5), 'H'));
      const open = t === 'NOPASS' || t === '';
      return { type: 'Wi-Fi network', level: 'amber', title: open ? `Joins an OPEN Wi-Fi network “${ssid}”` : `Joins the Wi-Fi network “${ssid}”`,
        detail: (open ? 'Anyone nearby can read unencrypted traffic on an open network. ' : '') + 'Fake hotspots with a real-sounding name are used to intercept logins. Join only if the code comes from the venue itself, and do not sign in to banking on public Wi-Fi.',
        fields: [['Network name', ssid || '—'], ['Security', open ? 'none (open network)' : t], ['Hidden network', hidden ? 'yes' : 'no']] };
    }
    if (/^tel:/i.test(s)) {
      const n = decodeURIComponent(s.slice(4));
      return { type: 'Phone call', level: 'amber', title: `Calls ${n}`, detail: 'Scam codes lead to fake “support” lines or premium-rate numbers. Check the number on the company’s official website before you call.', fields: [['Number', n]] };
    }
    if (/^(sms|smsto|mms|mmsto):/i.test(s)) {
      const rest = s.replace(/^[a-z]+:/i, ''), [num, ...b] = rest.split(/[:?]/), body = decodeURIComponent((b.join(':').replace(/^body=/i, '')) || '');
      return { type: 'Text message', level: 'amber', title: `Sends a text message to ${num}`, detail: 'A prepared SMS can subscribe you to a paid service or confirm something you did not mean to. Read the text and check the number before sending.', fields: [['Number', num || '—'], ['Message', body || '—']] };
    }
    if (/^mailto:/i.test(s) || /^matmsg:/i.test(s)) {
      const to = /^mailto:/i.test(s) ? decodeURIComponent(s.slice(7).split('?')[0]) : field(s.slice(7), 'TO');
      return { type: 'E-mail', level: 'green', title: `Writes an e-mail to ${to}`, detail: 'Opening a draft is harmless. Do not send passwords, codes or card details by e-mail.', fields: [['To', to || '—']] };
    }
    if (/^(bitcoin|ethereum|litecoin|monero|tron|solana|usdt|bnb):/i.test(s)) {
      const [scheme, rest] = [s.split(':')[0], s.split(':').slice(1).join(':')];
      return { type: 'Crypto payment', level: 'red', title: `Requests a ${scheme} payment`, detail: 'Crypto payments cannot be reversed. QR codes are a common way to swap in the scammer’s wallet address. Never pay a crypto QR from an unsolicited message, poster or “investment” offer.', fields: [['Address', rest.split('?')[0]], ['Details', rest.includes('?') ? rest.split('?')[1] : '—']] };
    }
    if (/^otpauth:\/\//i.test(s)) {
      let label = ''; try { label = decodeURIComponent(new URL(s).pathname.slice(1)); } catch { }
      return { type: 'Two-factor setup', level: 'amber', title: `Adds a 2FA code for “${label}”`, detail: 'Only scan these during setup, on the service’s own website. If someone sends you this code, they may be trying to link your authenticator to their account.', fields: [['Account', label || '—']] };
    }
    if (/^(javascript|data|file|intent|vbscript):/i.test(s))
      return { type: 'Script or local link', level: 'red', title: 'Runs code or opens a local resource', detail: 'Real QR codes do not need this. Do not open it.', fields: [['Content', s.slice(0, 120)]] };
    if (/^begin:vcard/i.test(s) || /^mecard:/i.test(s)) {
      const name = (/\nFN:(.*)/i.exec(s) || [])[1] || field(s.slice(7), 'N'), tel = (/\nTEL[^:]*:(.*)/i.exec(s) || [])[1] || field(s.slice(7), 'TEL');
      return { type: 'Contact card', level: 'green', title: `Adds a contact: ${(name || '').trim() || 'no name'}`, detail: 'Saving a contact is harmless, but treat its phone number and links like any other.', fields: [['Name', (name || '—').trim()], ['Phone', (tel || '—').trim()]] };
    }
    if (/^geo:/i.test(s)) return { type: 'Location', level: 'green', title: 'Opens a map location', detail: 'Harmless by itself.', fields: [['Coordinates', s.slice(4)]] };
    const link = /https?:\/\/[^\s"'<>]+/i.exec(s);
    if (link) return { type: 'Text with a link', level: null, url: link[0], fields: [['Text', s.slice(0, 300)]] };
    return { type: 'Plain text', level: 'green', title: 'Just text, no action', detail: 'This code only contains text. It does not open anything.', fields: [['Text', s.slice(0, 300)]] };
  }
  return { classify, ibanOk };
})();
if (typeof module !== 'undefined') module.exports = SCNPayload;
