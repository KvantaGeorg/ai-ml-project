'use strict';
let lastURL='';
function renderExplain(items){const box=$('explain');box.replaceChildren();const m=Math.max(.5,...items.map(i=>Math.abs(i.effect)));
 for(const it of items){const s=document.createElement('span');s.textContent=it.char;const a=Math.min(1,Math.abs(it.effect)/m);
  s.style.backgroundColor=it.effect>=0?`rgba(232,72,72,${(a*.75).toFixed(2)})`:`rgba(46,170,110,${(a*.7).toFixed(2)})`;s.title=(it.effect>=0?'+':'')+it.effect.toFixed(2)+' log-odds';box.append(s);}}
const ICON={ok:'✓',warn:'!',bad:'✕',unknown:'?'};
async function deepCheck(){const b=$('deep-button');b.disabled=true;b.textContent='Checking…';const list=$('deep-list');list.replaceChildren();
 try{const r=await fetch('api/check',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url:lastURL}),signal:AbortSignal.timeout(25000)});const d=await r.json();if(!r.ok)throw new Error(d.error||'Deep check failed.');
  for(const c of d.checks){const li=document.createElement('li');li.className='st-'+c.status;const i=document.createElement('b');i.textContent=ICON[c.status]||'?';const t=document.createElement('div');const h=document.createElement('strong');h.textContent=c.label;const p=document.createElement('p');p.textContent=c.detail;t.append(h,p);
   if(c.chain&&c.chain.length>1){const ol=document.createElement('ol');for(const hop of c.chain){const x=document.createElement('li');x.textContent=(hop.status||'')+' '+hop.url;ol.append(x);}t.append(ol);}li.append(i,t);list.append(li);}
  const nb=d.checks.filter(c=>c.status==='bad').length,nw=d.checks.filter(c=>c.status==='warn').length,n=d.checks.length,sm=$('deep-summary');
  sm.hidden=false;sm.className='deep-summary '+(nb?'bad':nw?'':'ok');sm.textContent=nb||nw?`${nb+nw} of ${n} checks found problems`+(nb?` (${nb} serious)`:'')+'.':`No problems found in ${n} checks.`;
  b.textContent=nb?'Warning signs found':'Deep check done';
  fuseAge(d.checks.find(c=>c.id==='age'));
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
fetch('model/deepcheck.json?v=v5').then(r=>r.ok?r.json():null).then(j=>deepModel=j).catch(()=>{});
// Learned deep check: hostname ensemble + domain age (RDAP), fitted on fresh data where the age is known.
function fuseAge(age){const el=$('deep-fused');el.hidden=true;const d=lastData;
  if(!deepModel||!d||d.known||d.redirect||!age||age.days==null)return;
  const p=Math.min(1-1e-6,Math.max(1e-6,d.ensemble_score)),z=Math.log(p/(1-p)),x=[z,Math.log1p(age.days),age.days<30?1:0,age.days<365?1:0];
  const q=1/(1+Math.exp(-(deepModel.intercept+x.reduce((s,v,i)=>s+v*deepModel.coef[i],0))));const pc=v=>v>=.995?'>99%':v<.005?'<1%':Math.round(v*100)+'%';
  const when=age.days<365?age.days+' days':(age.days/365).toFixed(1)+' years';
  el.hidden=false;el.className='deep-fused '+(q>=.7?'bad':q>=.3?'mid':'ok');
  el.textContent=`Risk with domain age: ${pc(d.ensemble_score)} → ${pc(q)} (domain registered ${when} ago). A second model, trained on fresh data, combines the address score with the domain's age.`;}
const STRICT={off:{amber:.3,red:.7},on:{amber:.15,red:.5}};
function render(data){
  const pct=p=>p>=.995?'>99%':p<.005?'<1%':Math.round(p*100)+'%';
  const r=data.redirect, shown=r&&!r.error?r:data, known=r?r.known:data.known;
  const sig=shown.signals||[], bad=!known&&sig.some(x=>x.level==='bad');
  const v=known?.03:(r&&r.error?null:shown.ensemble_score), T=$('strict-mode').checked?STRICT.on:STRICT.off;
  let level=v==null?'amber':(v>=T.red||bad)?'red':v>=T.amber?'amber':'green';
  if(r&&!r.known&&level==='green')level='amber';
  if(known&&!bad)level='green';
  const ACT={red:['✕','Do not enter passwords or card details here'],amber:['!','Not sure. Check the address yourself before you continue'],green:['✓','No clear warning signs']};
  let why;
  if(r)why=`This link passes through ${data.domain} and forwards to ${r.error?r.url:r.host}. Trusted sites are often used as a disguise, so the destination is what we score.`;
  else if(known)why=`${data.domain} is a known popular domain (Tranco top 10,000).`+(data.known==='known_path'?' Pages on big platforms can still be user-uploaded, so use Deep check if in doubt.':'');
  else if(bad&&v<T.red)why='The models are not sure, but the address imitates a known brand.';
  else if(level==='red')why='The address looks like typical phishing.';
  else if(level==='amber')why='Some signs point to phishing, some do not.';
  else why='The address does not look like typical phishing. That does not prove the site is safe.';
  $('action').className='action '+level;$('action-icon').textContent=ACT[level][0];$('action-text').textContent=ACT[level][1];$('verdict').textContent=why;
  $('result-url').textContent=data.url;$('result-domain').textContent=data.domain;
  $('ensemble-score').textContent=known?'<5%':v==null?'—':pct(v);
  const chip=known?['low','Known site']:bad?['high','Imitates a brand']:level==='red'?['high','High risk']:level==='amber'?['mid','Uncertain']:['low','Low risk'];
  $('risk-level').className='risk-chip '+chip[0];$('risk-level').textContent=chip[1];
  $('risk-bar').hidden=v==null;$('risk-bar').style.left=(Math.max(1,Math.min(99,(v??.5)*100)))+'%';
  $('score-meaning').textContent=known?'In our test data, fewer than 5 in 100 links on known popular domains were phishing.':v==null?'The destination could not be scored.':
    `Of 100 links that scored like this in our tests, about ${Math.max(1,Math.min(99,Math.round(v*100)))} were phishing.`+(bad&&v<T.red?' The models alone are not alarmed, but the lookalike check is: that is why the warning is red.':'');
  const ms=[shown.cnn_score,shown.transformer_score,shown.baseline_score].filter(x=>x!=null),k=ms.filter(x=>x>=.5).length;
  $('agreement').textContent=known?`Known-domain rule applied. The models alone would say ${pct(data.ensemble_score)}.`:!ms.length?'':
    k===ms.length?`All ${ms.length} models see a phishing pattern.`:k===0?`All ${ms.length} models agree: no phishing pattern.`:`The models disagree (${k} of ${ms.length} see phishing). Be more careful.`;
  $('ensemble-note').textContent=(r&&!r.error?`Score of the destination ${r.host}. `:'')+($('strict-mode').checked?'Strict mode: warns earlier, more false alarms.':'Calibrated ensemble of three models.');
  $('cnn-score').textContent=shown.cnn_score!=null?shown.cnn_score.toFixed(2):'—';$('transformer-score').textContent=shown.transformer_score!=null?shown.transformer_score.toFixed(2):'—';$('baseline-score').textContent=shown.baseline_score!=null?shown.baseline_score.toFixed(2):'—';
  const ul=$('why-list');ul.replaceChildren();$('why-list').parentElement.hidden=!sig.length;
  sig.forEach((x,i)=>{const li=document.createElement('li');li.className=x.level;if(i>=3)li.hidden=true;const b=document.createElement('b');b.textContent=x.level==='good'?'✓':x.level==='bad'?'✕':'!';
    const d=document.createElement('div');const h=document.createElement('strong');h.textContent=x.title;const p=document.createElement('p');p.textContent=x.detail;d.append(h,p);li.append(b,d);ul.append(li);});
  $('why-more').hidden=sig.length<=3;$('why-more').textContent=`Show ${sig.length-3} more`;
  renderExplain(shown.explanation||data.explanation);
}
$('why-more').onclick=()=>{$('why-list').querySelectorAll('li[hidden]').forEach(li=>li.hidden=false);$('why-more').hidden=true;};
$('strict-mode').checked=localStorage.getItem('scn-strict')==='1';
function strictInfo(){const t=window.SCN_EVIDENCE?.v5?.thresholds_v5;if(!t)return;const on=$('strict-mode').checked,a=t[on?'0.15':'0.3'];
  $('strict-info').textContent=`${on?'Strict':'Normal'} mode warns on ${Math.round(a.recall*100)}% of phishing links and on ${Math.round(a.false_alarms*100)}% of normal sites in our held-out test.`;}
$('strict-mode').onchange=()=>{localStorage.setItem('scn-strict',$('strict-mode').checked?'1':'0');strictInfo();if(lastData)render(lastData);};
async function check(url){
  const request=++requestNumber; status('Checking the address…');$('result').hidden=true;
  try{
    const data=await SCN.predict(url);if(request!==requestNumber)return;
    lastData=data;render(data);
    lastURL=data.url;$('deep-list').replaceChildren();$('deep-summary').hidden=true;$('deep-fused').hidden=true;$('deep-button').disabled=false;$('deep-button').textContent='Deep check ↗';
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
async function evidence(){try{const r=await fetch('model/evidence.json?v=v5');if(!r.ok)return;const d=await r.json();const v3=d.v3.sets,v4=d.v4,v5=d.v5.sets;window.SCN_EVIDENCE=d;strictInfo();
 const body=$('mtable').querySelector('tbody');const f=x=>x.toFixed(3);
 const rows=[...['CNN','Transformer','Logistic regression'].map(n=>[n+' (v5)',v5.phiusiil_test['v5_'+n],v5.fresh_holdout['v5_'+n]]),['Ensemble v3 (calibrated on PhiUSIIL)',v4.phiusiil_test.v3,v4.holdout.v3],['Ensemble v4 (re-calibrated on fresh data)',v4.phiusiil_test.v4,v4.holdout.v4],['Ensemble v5 (retrained with fresh data + lookalikes) · used here',v5.phiusiil_test.v5_ensemble,v5.fresh_holdout.v5_ensemble]];
 for(const [n,t,h] of rows){const tr=document.createElement('tr');if(n.includes('used here'))tr.className='best';for(const x of [n,f(t.f1),f(h.f1),f(h.roc_auc),(h.false_positive_rate*100).toFixed(1)+'%']){const td=document.createElement('td');td.textContent=x;tr.append(td);}body.append(tr);}
 $('sample-count').textContent=v3.test.rows.toLocaleString()+' old test URLs · fresh: '+v4.split.holdout_rows.toLocaleString()+' held-out URLs from PhishTank, OpenPhish and Tranco, never used for training or any choice · no domain overlap with training';
 for(const row of d.failures){const item=document.createElement('div');item.className='failure';const code=document.createElement('code');code.textContent=row.url;const p=document.createElement('p');p.textContent=(Number(row.prediction)?'Flagged a legitimate link. ':'Missed a phishing-labelled link. ')+row.reason_hypothesis;item.append(code,p);$('failure-list').append(item);}
}catch{}}
evidence();
$('deep-button').onclick=deepCheck;

SCN.load().catch(()=>status('Model files could not be loaded. Refresh the page.'));
if(new URLSearchParams(location.search).has('scan'))status('Tap Scan QR code to start the camera.');
