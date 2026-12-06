'use strict';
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
    const response=await fetch('/api/predict',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({url}),signal:AbortSignal.timeout(20000)});
    const data=await response.json();if(request!==requestNumber)return;
    if(!response.ok)throw new Error(data.error||'Could not check this link.');
    $('result-url').textContent=data.url;$('result-domain').textContent=data.domain;
    const flagged=data.cnn_score>=.5;$('verdict').className='verdict'+(flagged?' flagged':'');
    $('verdict').textContent=flagged?'Suspicious hostname pattern. Verify the destination independently.':'No strong hostname pattern detected. This does not mean the site is safe.';
    $('cnn-score').textContent=data.cnn_score.toFixed(3);$('baseline-score').textContent=data.baseline_score.toFixed(3);
    status('');$('result').hidden=false;$('result').scrollIntoView({behavior:'smooth',block:'start'});
  }catch(e){if(request===requestNumber)status(e.name==='TimeoutError'?'The check timed out. Please try again.':e.message);}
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
  try{const r=await fetch('/api/phone');const d=await r.json();phoneURL=d.url||'';
    if(!phoneURL&&location.protocol==='https:')phoneURL=location.origin+'/?scan=1';
    if(!phoneURL){$('phone-message').textContent='A public HTTPS link is not configured yet. Localhost only opens on this computer.';return;}
    $('phone-qr').src='/api/share-qr?url='+encodeURIComponent(phoneURL);$('phone-qr').hidden=false;$('copy-link').disabled=false;
    $('phone-message').textContent='Temporary demo link. Keep the host computer running.';
  }catch{$('phone-message').textContent='Could not load the phone link. Try again.';}
};
$('close-phone').onclick=()=>$('phone-dialog').close();
$('copy-link').onclick=async()=>{try{await navigator.clipboard.writeText(phoneURL);$('phone-message').textContent='Link copied.';}catch{$('phone-message').textContent=phoneURL;}};
async function evidence(){try{const r=await fetch('/api/evidence');if(!r.ok)return;const d=await r.json();$('cnn-f1').textContent=d.metrics.models.CNN.f1.toFixed(3);$('baseline-f1').textContent=d.metrics.models['Logistic regression'].f1.toFixed(3);$('sample-count').textContent=d.metrics.test_rows.toLocaleString()+' test URLs · domains separated from training';
 for(const row of d.failures){const item=document.createElement('div');item.className='failure';const code=document.createElement('code');code.textContent=row.url;const p=document.createElement('p');p.textContent=(Number(row.prediction)?'Flagged a legitimate link. ':'Missed a phishing-labelled link. ')+row.reason_hypothesis;item.append(code,p);$('failure-list').append(item);}
}catch{}}
evidence();
