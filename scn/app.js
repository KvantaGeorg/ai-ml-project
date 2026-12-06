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
  const bad=d.checks.some(c=>c.status==='bad');b.textContent=bad?'Warning signs found':'Deep check done';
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
    const next=await navigator.mediaDevices.getUserMedia({video:{facingMode:{ideal:facing},width:{ideal:1280},height:{ideal:720}},audio:false});
    if(ticket!==generation||!$('camera-dialog').open){next.getTracks().forEach(t=>t.stop());return;}
    stream=next;$('video').srcObject=stream;await $('video').play();
    $('camera-status').textContent='Hold the code steady inside the frame';
    tick(ticket);
  }catch(e){
    if(ticket!==generation)return;
    stopCamera();
    const messages={NotAllowedError:'Camera access was denied. Allow it in your browser settings, or choose a photo.',NotFoundError:'No camera found. You can upload a QR image instead.',NotReadableError:'Camera is in use. Close the other app and try again.'};
    $('camera-status').textContent=messages[e.name]||(e.message==='secure'?'Open the HTTPS phone link to use the camera. You can also choose a photo.':'Could not start the camera. Try taking or choosing a photo.');
  }
}
function tick(ticket){
  if(ticket!==generation||!stream)return;
  const video=$('video');
  if(video.readyState>=2&&video.videoWidth){
    const scale=Math.min(1,720/video.videoWidth);canvas.width=Math.round(video.videoWidth*scale);canvas.height=Math.round(video.videoHeight*scale);
    ctx.drawImage(video,0,0,canvas.width,canvas.height);
    const pixels=ctx.getImageData(0,0,canvas.width,canvas.height);
    const code=jsQR(pixels.data,pixels.width,pixels.height,{inversionAttempts:'attemptBoth'});
    if(code?.data){closeCamera();check(code.data);return;}
  }
  timer=setTimeout(()=>tick(ticket),140);
}
async function check(url){
  const request=++requestNumber; status('Checking the address…');$('result').hidden=true;
  try{
    const data=await SCN.predict(url);if(request!==requestNumber)return;
    $('result-url').textContent=data.url;$('result-domain').textContent=data.domain;
    const pct=p=>p>=.995?'>99%':p<.005?'<1%':Math.round(p*100)+'%';
    const r=data.redirect, shown=r&&!r.error?r:data;let flagged=shown.ensemble_score>=.5,msg,note='Calibrated ensemble of three models',head=pct(shown.ensemble_score);
    if(r){flagged=!r.known;if(r.known)head='Known';msg=`This link passes through ${data.domain} and forwards to another address: ${r.error?r.url:r.host}. Trusted sites are often used as a disguise. Judge the destination, not ${data.domain}.`;
      note=r.error?'Destination could not be scored: '+r.error:`Score of the destination ${r.host}`;if(r.error)head='—';}
    else if(data.known){msg='Known popular domain (Tranco top 10,000).'+(data.known==='known_path'?' Pages on big platforms can still be user-uploaded or redirect elsewhere. Use Deep check if in doubt.':'');
      head='Known';note=`Known-domain rule. The models alone would say ${pct(data.ensemble_score)}.`;flagged=false;}
    else msg=flagged?'Suspicious hostname pattern. Verify the destination independently.':'No strong hostname pattern detected. This does not mean the site is safe.';
    $('verdict').className='verdict'+(flagged?' flagged':'');$('verdict').textContent=msg;
    $('ensemble-score').textContent=head;$('ensemble-note').textContent=note;
    $('cnn-score').textContent=shown.cnn_score!=null?shown.cnn_score.toFixed(2):'—';$('transformer-score').textContent=shown.transformer_score!=null?shown.transformer_score.toFixed(2):'—';$('baseline-score').textContent=shown.baseline_score!=null?shown.baseline_score.toFixed(2):'—';
    renderExplain(shown.explanation||data.explanation);lastURL=data.url;$('deep-list').replaceChildren();$('deep-button').disabled=false;$('deep-button').textContent='Deep check ↗';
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
    const scale=Math.min(1,1600/Math.max(bitmap.width,bitmap.height));canvas.width=Math.round(bitmap.width*scale);canvas.height=Math.round(bitmap.height*scale);
    ctx.drawImage(bitmap,0,0,canvas.width,canvas.height);
    const pixels=ctx.getImageData(0,0,canvas.width,canvas.height);const code=jsQR(pixels.data,pixels.width,pixels.height,{inversionAttempts:'attemptBoth'});
    if(!code?.data)throw new Error('No readable QR found. Include all four corners and avoid glare.');
    await check(code.data);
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
async function evidence(){try{const r=await fetch('model/evidence.json');if(!r.ok)return;const d=await r.json();const v=d.v3.sets;
 const body=$('mtable').querySelector('tbody');for(const n of Object.keys(v.test.models)){const tr=document.createElement('tr');for(const x of [n,v.test.models[n].f1.toFixed(3),v.fresh.models[n].f1.toFixed(3),v.fresh.models[n].roc_auc.toFixed(3)]){const td=document.createElement('td');td.textContent=x;tr.append(td);}body.append(tr);}
 $('sample-count').textContent=v.test.rows.toLocaleString()+' old test URLs · '+v.fresh.rows.toLocaleString()+' fresh URLs from PhishTank, OpenPhish and Tranco · no domain overlap with training';
 for(const row of d.failures){const item=document.createElement('div');item.className='failure';const code=document.createElement('code');code.textContent=row.url;const p=document.createElement('p');p.textContent=(Number(row.prediction)?'Flagged a legitimate link. ':'Missed a phishing-labelled link. ')+row.reason_hypothesis;item.append(code,p);$('failure-list').append(item);}
}catch{}}
evidence();
$('deep-button').onclick=deepCheck;

SCN.load().catch(()=>status('Model files could not be loaded. Refresh the page.'));
if(new URLSearchParams(location.search).has('scan'))status('Tap Scan QR code to start the camera.');
