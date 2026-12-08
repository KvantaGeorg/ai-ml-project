// JS vs Python parity for all four models on every 40th fresh URL. Run: node scripts/check_web_parity.js (after evaluate_v3.py)
const fs=require('fs'),path=require('path');const root=require('path').resolve(__dirname,'..');
global.fetch=async p=>({ok:true,json:async()=>JSON.parse(fs.readFileSync(path.join(root,'scn',p.split('?')[0])))});
const SCN=require(path.join(root,'scn/infer.js'));
const lines=fs.readFileSync(path.join(root,process.argv[2]||'reports/fresh_predictions.csv'),'utf8').trim().split('\n');
const head=lines[0].split(',');const ix=n=>head.indexOf(n);
(async()=>{const mx={cnn:0,transformer:0,baseline:0,ensemble:0};let flips=0,n=0,err=0;const t=Date.now();
for(const line of lines.slice(1).filter((_,i)=>process.argv[2]||i%40===0)){const c=line.split(',');const url=c[0];
 try{const r=await SCN.predict(url);
 const ref={cnn:+c[ix('CNN')],transformer:+c[ix('Transformer')],baseline:+c[ix('Logistic regression')],ensemble:+c[ix('Ensemble (calibrated)')]};
 for(const k in mx)mx[k]=Math.max(mx[k],Math.abs(r[k+'_score']-ref[k]));if((r.ensemble_score>=.5)!=(ref.ensemble>=.5))flips++;n++;}catch(e){err++;if(err<3)console.log(url,e.message)}}
console.log({n,err,max_diff:mx,ensemble_flips:flips,ms_per_url_with_explanation:(Date.now()-t)/n});
const r=await SCN.predict('https://paypa1-secure-login.xyz');console.log(r.ensemble_score.toFixed(3),r.explanation.map(e=>e.char+(e.effect>0?'+':'')+e.effect.toFixed(2)).join(' '));})();
