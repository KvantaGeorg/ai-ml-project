'use strict';
let lastURL='';
function renderExplain(items){const box=$('explain');box.replaceChildren();const m=Math.max(.5,...items.map(i=>Math.abs(i.effect)));
 for(const it of items){const s=document.createElement('span');s.textContent=it.char;const a=Math.min(1,Math.abs(it.effect)/m);
  s.style.backgroundColor=it.effect>=0?`rgba(232,72,72,${(a*.75).toFixed(2)})`:`rgba(46,170,110,${(a*.7).toFixed(2)})`;s.title=(it.effect>=0?'+':'')+it.effect.toFixed(2)+' log-odds';box.append(s);}}
const ICON={ok:'✓',warn:'!',bad:'✕',unknown:'?'};
const AI_ST={phishing:'bad',unsure:'warn',safe:'ok'},AI_WORD={phishing:'Phishing',unsure:'Not sure',safe:'Looks safe'};
async function askAI(){const b=$('ai-button');b.disabled=true;b.textContent='Asking Claude…';const list=$('ai-list');list.replaceChildren();
 const row=(st,head,text,note)=>{const li=document.createElement('li');li.className='st-'+st;const i=document.createElement('b');i.textContent=ICON[st]||'?';const t=document.createElement('div');const h=document.createElement('strong');h.textContent=head;const p=document.createElement('p');p.textContent=text;t.append(h,p);if(note){const n=document.createElement('p');n.className='micro-note';n.textContent=note;t.append(n);}li.append(i,t);list.append(li);};
 try{const r=await fetch('api/ai',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:lastURL}),signal:AbortSignal.timeout(45000)});const d=await r.json();if(!r.ok)throw new Error(d.error||'Could not ask Claude.');
  for(const o of d.opinions){if(o.error){row('unknown',`${o.label} (${o.company})`,o.error);continue;}
   row(AI_ST[o.verdict]||'unknown',`${o.label}: ${AI_WORD[o.verdict]||o.verdict}`+(o.confidence!=null?` · ${o.confidence}% sure`:''),o.reason,`${o.model}${d.cached?' · saved answer from today':''} · saw: ${d.sent}`);}
  b.textContent='Claude answered';
 }catch(e){row('unknown','Claude',e.message||'Could not ask Claude.');b.disabled=false;b.textContent='Ask Claude again';}}
async function deepCheck(){const b=$('deep-button');b.disabled=true;b.textContent='Checking…';const list=$('deep-list');list.replaceChildren();
 try{const r=await fetch('api/check',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:lastURL}),signal:AbortSignal.timeout(25000)});const d=await r.json();if(!r.ok)throw new Error(d.error||'Deep check failed.');
  for(const c of d.checks){const li=document.createElement('li');li.className='st-'+c.status;const i=document.createElement('b');i.textContent=ICON[c.status]||'?';const t=document.createElement('div');const h=document.createElement('strong');h.textContent=c.label;const p=document.createElement('p');p.textContent=c.detail;t.append(h,p);
   if(c.chain&&c.chain.length>1){const ol=document.createElement('ol');for(const hop of c.chain){const x=document.createElement('li');x.textContent=(hop.status||'')+' '+hop.url;ol.append(x);}t.append(ol);}li.append(i,t);list.append(li);}
  const nb=d.checks.filter(c=>c.status==='bad').length,nw=d.checks.filter(c=>c.status==='warn').length,n=d.checks.length,sm=$('deep-summary');
  sm.hidden=false;sm.className='deep-summary '+(nb?'bad':nw?'':'ok');sm.textContent=nb||nw?`${nb+nw} of ${n} checks found problems`+(nb?` (${nb} serious)`:'')+'.':`No problems found in ${n} checks.`;
  b.textContent=nb?'Warning signs found':'Deep check done';
  fuseAge(d.checks.find(c=>c.id==='age'));
  const rc=d.checks.find(c=>c.id==='redirects'),fin=rc&&rc.chain&&rc.chain.length>1?rc.chain.at(-1).url:null;
  if(fin&&lastData&&!lastData.redirect){try{const dest=await SCN.predict(fin,1);if(dest.domain!==lastData.domain){lastData.redirect=dest;render(lastData);$('deep-dest').hidden=false;
    $('deep-dest').textContent=`This link really ends at ${dest.host}. The verdict above now scores that destination.`;}}catch{}}
 }catch(e){const li=document.createElement('li');li.className='st-unknown';li.textContent=e.message||'Deep check failed.';list.append(li);b.disabled=false;b.textContent='Try deep check again';}}
const $=id=>document.getElementById(id);
let stream=null, timer=null, generation=0, facing='environment', requestNumber=0;
const canvas=document.createElement('canvas'), ctx=canvas.getContext('2d',{willReadFrequently:true});
function status(text){$('status').textContent=text;}
function stopCamera(){generation++;clearTimeout(timer);if(stream)stream.getTracks().forEach(t=>t.stop());stream=null;$('video').srcObject=null;}
function closeCamera(){stopCamera();$('camera-dialog').close();}
async function startCamera(){
  stopCamera(); const ticket=generation;
  if(!$('camera-dialog').open)$('camera-dialog').showModal();
  $('camera-status').textContent='Starting camera…';
  try{
    if(!window.isSecureContext||!navigator.mediaDevices?.getUserMedia)throw new Error('secure');
    const next=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:facing},width:{ideal:1920},height:{ideal:1080}},audio:false});
    if(ticket!==generation||!$('camera-dialog').open){next.getTracks().forEach(t=>t.stop());return;}
    stream=next;$('video').srcObject=stream;await $('video').play();
    stream.getVideoTracks()[0]?.applyConstraints({advanced:[{focusMode:'continuous'}]}).catch(()=>{});
    $('camera-status').textContent='Point at one code. Keep it inside the frame';
    tick(ticket);
  }catch(e){
    if(ticket!==generation)return;
    stopCamera();
    const messages={NotAllowedError:'Camera access was denied. Allow it in your browser settings, or choose a photo.',NotFoundError:'No camera found. You can upload a QR image instead.',NotReadableError:'Camera is in use. Close the other app and try again.'};
    $('camera-status').textContent=messages[e.name]||(e.message==='secure'?'Open the HTTPS phone link to use the camera. You can also choose a photo.':'Could not start the camera. Try taking or choosing a photo.');
  }
}
// Scanning. jsQR fails when several codes are in view (neighbours' finder patterns confuse it), and a whole
// downscaled frame makes each code small. So decode the centre of the frame, cycling through crop sizes, and use
// the browser's native BarcodeDetector first where it exists (Chrome on Android), picking the code nearest the centre.
const detector=(()=>{try{return 'BarcodeDetector' in window?new BarcodeDetector({formats:['qr_code']}):null}catch{return null}})();
const CROPS=[.5,.72,.36,1];let pass=0;
function decodeRegion(src,w,h,frac,invert){
  const side=Math.min(w,h)*frac,out=Math.min(640,Math.round(side));
  canvas.width=canvas.height=out;ctx.drawImage(src,(w-side)/2,(h-side)/2,side,side,0,0,out,out);
  const px=ctx.getImageData(0,0,out,out);return jsQR(px.data,out,out,{inversionAttempts:invert?'attemptBoth':'dontInvert'})?.data||null;
}
async function nativeDetect(src,w,h){
  if(!detector)return null;
  try{const r=await detector.detect(src);if(!r.length)return null;
    const d=c=>{const b=c.boundingBox;return (b.x+b.width/2-w/2)**2+(b.y+b.height/2-h/2)**2;};
    return r.sort((a,b)=>d(a)-d(b))[0].rawValue||null;}catch{return null}
}
async function decodeImage(src,w,h,thorough){
  let data=await nativeDetect(src,w,h);if(data)return data;
  if(!thorough){data=decodeRegion(src,w,h,CROPS[pass%CROPS.length],pass%8===7);pass++;return data;}
  for(const f of CROPS){data=decodeRegion(src,w,h,f,true);if(data)return data;}
  const scale=Math.min(1,1600/Math.max(w,h));canvas.width=Math.round(w*scale);canvas.height=Math.round(h*scale);
  ctx.drawImage(src,0,0,canvas.width,canvas.height);const px=ctx.getImageData(0,0,canvas.width,canvas.height);
  return jsQR(px.data,px.width,px.height,{inversionAttempts:'attemptBoth'})?.data||null;
}
async function tick(ticket){
  if(ticket!==generation||!stream)return;
  const video=$('video');
  if(video.readyState>=2&&video.videoWidth){
    const data=await decodeImage(video,video.videoWidth,video.videoHeight,false);
    if(ticket!==generation)return;
    if(data){navigator.vibrate?.(40);closeCamera();check(data);return;}
  }
  timer=setTimeout(()=>tick(ticket),40);
}
let lastData=null,deepModel=null;
fetch('model/deepcheck.json?v=v6.15').then(r=>r.ok?r.json():null).then(j=>deepModel=j).catch(()=>{});
// Learned deep check: hostname ensemble + domain age (RDAP), fitted on fresh data where the age is known.
// Learned deep check (scripts/train_deepcheck.py): stage-2 address score + domain age, fitted on fresh data.
// Certificate facts were tested too and added nothing on top of stage 2, so they are shown but not used in the score.
function fuseAge(age){const el=$('deep-fused');el.hidden=true;const d=lastData,M=deepModel&&deepModel.models&&deepModel.models[deepModel.use];
  if(!M||!d||d.known||d.redirect||d.stage2_score==null||!age||age.days==null)return;
  const p=Math.min(1-1e-6,Math.max(1e-6,d.stage2_score)),z=Math.log(p/(1-p)),x=[z,Math.log1p(age.days),age.days<30?1:0,age.days<365?1:0];
  const q=1/(1+Math.exp(-(M.intercept+x.reduce((s,v,i)=>s+v*M.coef[i],0))));
  const when=age.days<365?age.days+' days':(age.days/365).toFixed(1)+' years';
  const qq=sgm(lgt(q)+lgt(FIT)-lgt(M.fit_phishing_share));// same 0.3 / 0.7 colour thresholds as the main score
  el.hidden=false;el.className='deep-fused '+(qq>=.7?'bad':qq>=.3?'mid':'ok');
  el.textContent=`Chance with domain age: ${rpct(real(d.stage2_score))} → ${rpct(real(q,M.fit_phishing_share))} (domain registered ${when} ago). A second model, trained on fresh data, combines the address score with the domain's age.`;}
const STRICT={off:{amber:.3,red:.7},on:{amber:.15,red:.5}};
// Link shorteners and QR-code redirect services: their domain says nothing about where the link goes (same list as
// scripts/build_allowlist.py). They get amber and an automatic deep check that follows the redirect.
const SHORT=new Set(['bit.ly','tinyurl.com','t.co','goo.gl','ow.ly','is.gd','buff.ly','rebrand.ly','cutt.ly','shorturl.at','tiny.cc','rb.gy','t.ly','s.id','lnkd.in','qrco.de','bitly.com','v.gd','shorte.st','adf.ly','bl.ink','short.io','tiny.one','urlz.fr','clck.ru','u.to','linktr.ee','me-qr.com','qr-code-generator.com','go.link','surl.li','urlr.me','dub.sh','ln.run','qrcode-monkey.com','qr.io','l.ead.me','page.link','app.link']);
let lastV=null;
// Prior shift. The ensemble was fitted on a test set where 51% of links were phishing, so its raw score answers
// "if half of all links were phishing". Real scans are mostly safe: we assume 3 in 100 (PI). Adding
// logit(PI) - logit(FIT) restates the score for real life (checked on the holdout re-weighted to 3%: ECE 0.002,
// reports/prevalence_v5.json; v6 is calibrated on the same fresh_stack). The shift is monotone, so the colour decisions keep using the raw thresholds above.
const PI=.03,FIT=.51,lgt=p=>Math.log(p/(1-p)),sgm=z=>1/(1+Math.exp(-z));
const real=(p,fit=FIT)=>sgm(lgt(Math.min(1-1e-6,Math.max(1e-6,p)))+lgt(PI)-lgt(fit));
const rpct=q=>q>=.995?'>99%':q<.001?'<0.1%':q<.1?(Math.round(q*1000)/10)+'%':Math.round(q*100)+'%';
function realText(q){const n=q<.1?`about ${Math.max(1,Math.round(q*1000))} in 1,000`:`about ${Math.round(q*100)} in 100`,x=q/PI;
  return `If about 3 in 100 links people scan are phishing, then ${n} links that score like this are phishing`+
    (x>=2?` — ${x>=10?Math.round(x):x.toFixed(1)}× the usual rate.`:x<=.5?` — ${x<=.1?'less than a tenth of':'about '+(x<=.2?'a fifth':x<=.4?'a third':'half')+' of'} the usual rate.`:', close to the usual rate.');}
function render(data){
  const pct=p=>p>=.995?'>99%':p<.005?'<1%':Math.round(p*100)+'%';
  const r=data.redirect, shown=r&&!r.error?r:data, st=shown.stage2_score!=null&&!(r&&r.error);
  // With the learned stage 2 there is no hand-written known-domain rule: popularity is one of its inputs.
  // Its probability is calibrated on the same 50/50 fresh holdout as the ensemble (ECE ~0.03), so thresholds and the prior shift still apply.
  const known=st?null:(r?r.known:data.known);
  const sig=shown.signals||[], bad=!known&&sig.some(x=>x.level==='bad');
  const v=known?.03:(r&&r.error?null:st?shown.stage2_score:shown.ensemble_score), T=$('strict-mode').checked?STRICT.on:STRICT.off;
  const popular=st&&shown.stage2.rank&&shown.stage2.context<-.3;
  // With stage 2 the brand imitation is a learned input (brand_bad / brand_tld), so it no longer forces red.
  // The lookalike signal only keeps such a link from getting a green tick.
  let level=v==null?'amber':(v>=T.red||(bad&&!st))?'red':v>=T.amber?'amber':'green';
  if(bad&&st&&level==='green')level='amber';
  if(r&&!r.known&&level==='green')level='amber';
  const short=!r&&SHORT.has(data.domain);if(short&&level==='green')level='amber';lastV=short?null:v;
  if(known&&!bad)level='green';
  const ACT={red:['✕','Do not enter passwords or card details here'],amber:['!','Not sure. Check the address yourself before you continue'],green:['✓','No clear warning signs']};
  let why;
  if(short)why=`${data.domain} is a link shortener: the address hides where it really goes. Deep check follows it and scores the destination.`;
  else if(r)why=`This link passes through ${data.domain} and forwards to ${r.error?r.url:r.host}. Trusted sites are often used as a disguise, so the destination is what we score.`;
  else if(known)why=(data.known==='known_sub'?`${data.host.replace(/^www\./,'')} belongs to ${data.domain}, a known popular domain (Tranco top 10,000 or popular in Lithuania).`:`${data.domain} is a known popular domain (Tranco top 10,000 or popular in Lithuania).`)+(data.known==='known_path'?' Pages on big platforms can still be user-uploaded, so use Deep check if in doubt.':'');
  else if(bad&&v<T.red)why=st?'The address imitates a known brand. The learned model counts that in, but is not sure enough for red: check the address carefully.':'The models are not sure, but the address imitates a known brand.';
  else if(level==='green'&&popular)why=`${shown.domain} is a popular site (#${shown.stage2.rank.toLocaleString('en')} in Tranco) and the address looks normal.`;
  else if(level!=='green'&&st&&shown.stage2.sub&&(shown.stage2.context>.3||shown.stage2.abused))why=`${shown.domain} is a big platform where anyone can publish pages under its name. This page is not checked by the platform.`;
  else if(level==='red')why='The address looks like typical phishing.';
  else if(level==='amber')why='Some signs point to phishing, some do not.';
  else why='The address does not look like typical phishing. That does not prove the site is safe.';
  $('action').className='action '+level;$('action-icon').textContent=ACT[level][0];$('action-text').textContent=ACT[level][1];$('verdict').textContent=why;
  feedbackFor({host:(r&&!r.error?r.host:data.host),score:v,level});
  $('result-url').textContent=data.url;$('result-domain').textContent=data.domain;
  $('ensemble-score').textContent=known?'<0.1%':v==null?'—':rpct(real(v));
  const chip=short?['mid','Short link']:known?['low','Known site']:bad?[level==='red'?'high':'mid','Imitates a brand']:level==='green'&&popular?['low','Popular site']:bad?['high','Imitates a brand']:level==='red'?['high','High risk']:level==='amber'?['mid','Uncertain']:['low','Low risk'];
  $('risk-level').className='risk-chip '+chip[0];$('risk-level').textContent=chip[1];
  $('risk-bar').hidden=v==null;$('risk-bar').style.left=(Math.max(1,Math.min(99,(v??.5)*100)))+'%';
  $('score-meaning').textContent=known?'Phishing on known popular domains is very rare: in our tests fewer than 5 in 100 of them were phishing even when half of all test links were.':v==null?'The destination could not be scored.':
    realText(real(v))+(bad&&v<T.red&&!st?' The models alone are not alarmed, but the lookalike check is: that is why the warning is red.':'');
  const ms=[shown.cnn_score,shown.transformer_score,shown.baseline_score].filter(x=>x!=null),k=ms.filter(x=>x>=.5).length;
  $('agreement').textContent=known?`Known-domain rule applied. The models alone would give a test score of ${pct(data.ensemble_score)}.`:!ms.length?'':
    k===ms.length?`All ${ms.length} models see a phishing pattern.`:k===0?`All ${ms.length} models agree: no phishing pattern.`:`The models disagree (${k} of ${ms.length} see phishing). Be more careful.`;
  const s2=$('s2-parts');s2.hidden=!st||known;
  if(st&&!known){const f=x=>(x>=0?'+':'−')+Math.abs(x).toFixed(1),w=x=>Math.abs(x)<.3?'barely changes':x>0?'raises':'lowers';const S=shown.stage2;
    s2.textContent=`How the score was built (log-odds): start ${f(S.base)}, address text ${f(S.text)} (${w(S.text)} the risk), site popularity ${f(S.context)} (${w(S.context)} it)`+(S.brandPart?`, brand imitation ${f(S.brandPart)} (${w(S.brandPart)} it).`:'.');}
  $('ensemble-note').textContent=(r&&!r.error?`Score of the destination ${r.host}. `:'')+(v!=null&&!known?`Test score ${pct(v)} (on our 50/50 test set). `:'')+($('strict-mode').checked?'Strict mode: warns earlier, more false alarms.':st?'Three models read the address; a learned second stage adds how popular the site is.':'Calibrated ensemble of three models.');
  $('cnn-score').textContent=shown.cnn_score!=null?shown.cnn_score.toFixed(2):'—';$('transformer-score').textContent=shown.transformer_score!=null?shown.transformer_score.toFixed(2):'—';$('baseline-score').textContent=shown.baseline_score!=null?shown.baseline_score.toFixed(2):'—';
  const ul=$('why-list');ul.replaceChildren();$('why-list').parentElement.hidden=!sig.length;
  sig.forEach((x,i)=>{const li=document.createElement('li');li.className=x.level;if(i>=3)li.hidden=true;const b=document.createElement('b');b.textContent=x.level==='good'?'✓':x.level==='bad'?'✕':'!';
    const d=document.createElement('div');const h=document.createElement('strong');h.textContent=x.title;const p=document.createElement('p');p.textContent=x.detail;d.append(h,p);li.append(b,d);ul.append(li);});
  $('why-more').hidden=sig.length<=3;$('why-more').textContent=`Show ${sig.length-3} more`;
  renderExplain(shown.explanation||data.explanation);
}
$('why-more').onclick=()=>{$('why-list').querySelectorAll('li[hidden]').forEach(li=>li.hidden=false);$('why-more').hidden=true;};
$('strict-mode').checked=localStorage.getItem('scn-strict')==='1';
function strictInfo(){const t=window.SCN_EVIDENCE?.stage2?.thresholds||window.SCN_EVIDENCE?.v6?.thresholds_v6;if(!t)return;const on=$('strict-mode').checked,a=t[on?'0.15':'0.3'];
  $('strict-info').textContent=`${on?'Strict':'Normal'} mode warns on ${Math.round(a.recall*100)}% of phishing links and on ${Math.round(a.false_alarms*100)}% of normal sites in our held-out test. Per 1,000 scans with 30 phishing links: about ${Math.round(30*a.recall)} caught, ${Math.round(970*a.false_alarms)} false alarms.`;}
$('strict-mode').onchange=()=>{localStorage.setItem('scn-strict',$('strict-mode').checked?'1':'0');strictInfo();if(lastData)render(lastData);};
function renderPayload(P){
  feedbackFor(null);
  const ACT={red:'✕',amber:'!',green:'✓'};$('result').classList.add('payload-mode');
  $('action').className='action '+P.level;$('action-icon').textContent=ACT[P.level];$('action-text').textContent=P.title;$('verdict').textContent=P.detail;
  $('domain-label').textContent='WHAT THIS QR CODE DOES';$('result-domain').textContent=P.type;$('url-label').textContent='RAW CONTENT · NOTHING WAS OPENED';
  const dl=$('payload');dl.replaceChildren();for(const [k,v] of P.fields){const dt=document.createElement('dt');dt.textContent=k;const dd=document.createElement('dd');dd.textContent=v;dl.append(dt,dd);}dl.hidden=false;
}
// "Wrong result?": sends only the site name (never the path or query), the score, the verdict and the user's answer.
// Kept on this phone too. The server stores it only if a database is configured (see api/feedback.js).
let fb=null;
function feedbackFor(x){fb=x;$('feedback').hidden=!x;$('feedback-thanks').hidden=true;$('feedback').querySelectorAll('button').forEach(b=>{b.hidden=false;b.disabled=false;});}
$('feedback').addEventListener('click',async e=>{
  const b=e.target.closest('button');if(!b||!fb)return;
  const item={host:fb.host,score:fb.score==null?null:Math.round(fb.score*1000)/1000,verdict:fb.level,label:b.dataset.label,model:SCN.version||'v6',at:new Date().toISOString().slice(0,10)};
  $('feedback').querySelectorAll('button').forEach(x=>x.disabled=true);
  try{const k='scn-feedback',l=JSON.parse(localStorage.getItem(k)||'[]');l.push(item);localStorage.setItem(k,JSON.stringify(l.slice(-200)));}catch{}
  let sent=false,dup=false,limit=false;try{const r=await fetch('/api/feedback',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(item)});sent=r.ok;limit=r.status===429;if(r.ok)dup=!!(await r.json()).duplicate;}catch{}
  $('feedback').querySelectorAll('button').forEach(x=>x.hidden=true);const t=$('feedback-thanks');t.hidden=false;
  t.textContent=dup?'You already answered for this site today. Thank you!':sent?'Thank you. We check every answer before it helps train the next model.':limit?'Thank you. You reached today\'s limit of answers; this one is saved on this device.':'Thank you. Saved on this device (the server could not take it right now).';
});
async function check(url){
  const request=++requestNumber; status('Checking the address…');$('result').hidden=true;
  const P=typeof SCNPayload!=='undefined'?SCNPayload.classify(url):null,raw=url;
  $('result').classList.remove('payload-mode');$('payload').hidden=true;$('text-note').hidden=true;$('domain-label').textContent='ACTUAL DOMAIN';$('url-label').textContent='FULL ADDRESS · NOT OPENED';
  if(P&&!P.url){lastData=null;renderPayload(P);$('result-url').textContent=raw;status('');$('result').hidden=false;$('result').scrollIntoView({behavior:'smooth',block:'start'});return;}
  if(P&&P.url)url=P.url;
  try{
    const data=await SCN.predict(url);if(request!==requestNumber)return;
    lastData=data;render(data);
    $('deep-dest').hidden=true;$('deep-auto').hidden=true;
    const auto=SHORT.has(data.domain)?'it is a short link':data.redirect?'the link forwards to another address':lastV!=null&&lastV>=.3&&lastV<.7?'the models are unsure':null;
    if(auto){$('deep-auto').hidden=false;$('deep-auto').textContent=`Deep check started automatically because ${auto}.`;setTimeout(deepCheck,0);}
    if(P&&P.url){$('text-note').hidden=false;$('text-note').textContent='The QR code contains text with this link inside: “'+raw.slice(0,160)+(raw.length>160?'…':'')+'”. Only the link was checked.';}
    lastURL=data.url;$('deep-list').replaceChildren();$('deep-summary').hidden=true;$('deep-fused').hidden=true;$('deep-button').disabled=false;$('deep-button').textContent='Deep check ↗';$('ai-list').replaceChildren();$('ai-button').disabled=false;$('ai-button').textContent='Ask Claude ↗';
    status('');$('result').hidden=false;$('result').scrollIntoView({behavior:'smooth',block:'start'});
  }catch(e){if(request===requestNumber)status(e.message||'Could not check this link.');}
}
async function readFile(file){
  if(!file)return;
  closeCamera();status('Reading QR code…');
  if(file.size>10*1024*1024){status('Choose an image smaller than 10 MB.');return;}
  let bitmap;
  try{
    bitmap=await createImageBitmap(file);
    if(bitmap.width*bitmap.height>20_000_000)throw new Error('Image exceeds 20 megapixels. Resize it first.');
    const data=await decodeImage(bitmap,bitmap.width,bitmap.height,true);
    if(!data)throw new Error('No readable QR found. Include all four corners and avoid glare.');
    await check(data);
  }catch(e){status(e.message||'Could not read the image. Try a JPG or PNG.');}
  finally{bitmap?.close();$('image-input').value='';$('photo-input').value='';}
}
$('start-camera').onclick=startCamera;$('scan-again').onclick=startCamera;
$('close-camera').onclick=closeCamera;$('camera-dialog').addEventListener('cancel',stopCamera);$('camera-dialog').addEventListener('close',stopCamera);
$('switch-camera').onclick=()=>{facing=facing==='environment'?'user':'environment';startCamera();};
$('take-photo').onclick=()=>{closeCamera();$('photo-input').click();};
$('upload-button').onclick=()=>$('image-input').click();
$('image-input').onchange=e=>readFile(e.target.files[0]);$('photo-input').onchange=e=>readFile(e.target.files[0]);
$('paste-button').onclick=()=>{const show=$('url-form').hidden;$('url-form').hidden=!show;$('paste-button').setAttribute('aria-expanded',String(show));if(show)$('url').focus();};
$('url-form').onsubmit=e=>{e.preventDefault();check($('url').value);};
document.addEventListener('visibilitychange',()=>{if(document.hidden)closeCamera();});window.addEventListener('pagehide',stopCamera);
let phoneURL='';
$('phone-button').onclick=async()=>{
  $('phone-message').textContent='';$('phone-qr').hidden=true;$('copy-link').disabled=true;$('phone-dialog').showModal();
  try{const r=await fetch('public-url.txt',{cache:'no-store'});phoneURL=r.ok?(await r.text()).trim():'';}catch{phoneURL='';}
  if(phoneURL){$('phone-qr').src='phone-qr.png';$('phone-qr').hidden=false;}
  else phoneURL=location.href.split('#')[0].split('?')[0]+'?scan=1';
  $('copy-link').disabled=false;
  $('phone-message').textContent=location.protocol==='https:'||phoneURL.startsWith('https:')?phoneURL:'Camera access needs the HTTPS link. Localhost only opens on this computer.';
};
$('close-phone').onclick=()=>$('phone-dialog').close();
$('copy-link').onclick=async()=>{try{await navigator.clipboard.writeText(phoneURL);$('phone-message').textContent='Link copied.';}catch{$('phone-message').textContent=phoneURL;}};
async function evidence(){try{const r=await fetch('model/evidence.json?v=v6.15');if(!r.ok)return;const d=await r.json();const v3=d.v3.sets,v4=d.v4,v5=d.v5.sets,v6=d.v6.sets,sub=v6.legit_subdomains_test;window.SCN_EVIDENCE=d;strictInfo();
 const body=$('mtable').querySelector('tbody');const f=x=>x.toFixed(3);
 const rows=[...['CNN','Transformer','Logistic regression'].map(n=>[n,v6.phiusiil_test['v6_'+n],v6.fresh_holdout['v6_'+n]]),['All three together',v6.phiusiil_test.v6_ensemble,v6.fresh_holdout.v6_ensemble,sub['v6_flagged_at_0.5']]];
 const s2=d.stage2&&d.stage2.sets,D='D. stage 2 (learned, no rules)';
 if(s2)for(const [k,n] of [['E. stage 2 + brand features (learned)','+ popularity and brand imitation · used here']]){
   const ph=s2['phiusiil_test (fair for popularity)'][k],ho=s2['fresh_holdout (optimistic for popularity)'][k];if(ph&&ho)rows.push([n,{f1:ph.f1},{f1:ho.f1,roc_auc:ho.auc,false_positive_rate:ho.false_alarms},s2.legit_subdomains_test[k].flagged]);}
 for(const [n,t,h,sf] of rows){const tr=document.createElement('tr');if(n.includes('used here'))tr.className='best';for(const x of [n,f(t.f1),f(h.f1),f(h.roc_auc),(h.false_positive_rate*100).toFixed(1)+'%',sf==null?'—':(sf*100).toFixed(0)+'%']){const td=document.createElement('td');td.textContent=x;tr.append(td);}body.append(tr);}
 const w=s2&&s2['wikidata_legit (not from Tranco)'],E='E. stage 2 + brand features (learned)';
 if(w)$('fair-note').textContent=`Fair check for false alarms: ${w.rows.toLocaleString()} official websites from Wikidata (universities, museums, towns, companies; chosen by editors, not by traffic; ${(w.in_popularity_table*100).toFixed(0)}% are in our popularity list). The models alone flag ${(w['A. models only'].flagged*100).toFixed(1)}% of them, with stage 2 it is ${(w[E].flagged*100).toFixed(1)}%: stage 2 helps on subdomains and lookalikes, but it is harder on small honest sites.`;
 if(d.parts){const pb=$('ptable').querySelector('tbody'),pc=x=>(x*100).toFixed(1)+'%';
  for(const [k,v] of Object.entries(d.parts)){if(/ only$/.test(k))continue;const tr=document.createElement('tr');if(k.startsWith('all three'))tr.className='best';
   for(const x of [k,f(v.phiusiil_test.f1),f(v.fresh_holdout.f1),pc(v.wikidata_legit.flagged),pc(v.legit_subdomains_test.flagged),pc(v.temporal_new_phishing.caught)]){const td=document.createElement('td');td.textContent=x;tr.append(td);}pb.append(tr);}}
 $('sample-count').textContent=v3.test.rows.toLocaleString()+' old test URLs · fresh: '+v4.split.holdout_rows.toLocaleString()+' held-out URLs from PhishTank, OpenPhish and Tranco, never used for training or any choice · no domain overlap with training';
}catch{}}
evidence();
// the film plays muted while it is on screen and pauses when it is not; nothing is downloaded before that
(()=>{const v=$('reel'),b=$('reel-toggle');if(!v)return;let off=matchMedia('(prefers-reduced-motion: reduce)').matches;
 const show=()=>{b.textContent=v.paused?'▶':'❚❚';b.setAttribute('aria-label',v.paused?'Play the film':'Pause the film');};
 b.onclick=()=>{off=!v.paused;v.paused?v.play().catch(()=>{}):v.pause();};v.onplay=v.onpause=show;show();
 new IntersectionObserver(([e])=>{if(e.isIntersecting&&!off)v.play().catch(()=>{});else v.pause();},{threshold:.5}).observe(v);})();
$('deep-button').onclick=deepCheck;$('ai-button').onclick=askAI;

SCN.warm().catch(()=>status('Model files could not be loaded. Refresh the page.'));
if(new URLSearchParams(location.search).has('scan'))status('Tap Scan QR code to start the camera.');
