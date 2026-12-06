from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import json
import joblib
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,roc_auc_score,confusion_matrix,ConfusionMatrixDisplay
from src.cnn import URLCNN
from src.preprocessing import encode_urls
ROOT=Path(__file__).resolve().parents[1]

def hypothesis(url,truth):
    notes = {
        'https://www.dixxon.com': 'Short brand-like name with repeated x; score is close to 0.5. Hypothesis: learned spelling patterns triggered a borderline false alarm.',
        'https://www.raw-health-coach.com': 'Two hyphens in a legitimate name; score is close to 0.5. Hypothesis: the model overweights the segmented hostname pattern.',
        'https://www.doc88.com': 'Letters mixed with digits in a legitimate hostname. Hypothesis: digit-related patterns learned from phishing examples caused the false alarm.',
        'http://www.aresync.com': 'Short .com hostname with no visible attack context. Hypothesis: hostname-only input lacks evidence needed to distinguish this labelled phishing example.',
        'http://www.wifizone.org': 'Readable .org hostname. Hypothesis: ordinary word-like structure resembles legitimate hosts; neither .org nor readability proves safety.'
    }
    if url in notes: return notes[url]
    if truth==0:
        return 'False alarm: a legitimate address may share lexical patterns with phishing training examples. Hypothesis; not a verified cause.'
    return 'Missed phishing: hostname-only input omits the page/path where an attack may occur. The host may resemble legitimate training hosts. Hypothesis, not a verified cause.'

def main():
    torch.set_num_threads(4)
    df=pd.read_csv(ROOT/'data/processed/test.csv')
    model=URLCNN(); model.load_state_dict(torch.load(ROOT/'model/cnn.pt',map_location='cpu',weights_only=True)); model.eval()
    x=torch.from_numpy(encode_urls(df.url.tolist()))
    with torch.inference_mode(): cnn=torch.cat([torch.sigmoid(model(b)) for b in x.split(512)]).numpy()
    baseline=joblib.load(ROOT/'model/baseline.joblib').predict_proba(df.url)[:,1]
    result={'test_rows':len(df),'threshold':.5,'models':{},'caveat':'Hostname-only model; historical single-source dataset. Test reused after a full-URL experiment; exploratory results, not externally validated. Domain-disjoint split.'}
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,(name,scores) in zip(axes, [('CNN',cnn),('Logistic regression',baseline)]):
        pred=scores>=.5; tn,fp,fn,tp=confusion_matrix(df.label,pred).ravel()
        result['models'][name]={'accuracy':accuracy_score(df.label,pred),'precision':precision_score(df.label,pred),
            'recall':recall_score(df.label,pred),'f1':f1_score(df.label,pred),'false_positive_rate':float(fp/(fp+tn)),
            'roc_auc':roc_auc_score(df.label,scores)}
        ConfusionMatrixDisplay.from_predictions(df.label,pred,display_labels=['Legitimate','Phishing'],ax=ax,colorbar=False); ax.set_title(name)
    fig.tight_layout(); fig.savefig(ROOT/'reports/confusion_matrix.png',dpi=150); plt.close(fig)
    (ROOT/'reports/metrics.json').write_text(json.dumps(result,indent=2))
    df['cnn_score']=cnn; df['baseline_score']=baseline; df['prediction']=(cnn>=.5).astype(int)
    df.to_csv(ROOT/'reports/test_predictions.csv',index=False)
    mistakes=df[df.prediction!=df.label]
    # Deterministic examples from both error classes, without changing the model.
    chosen=pd.concat([mistakes[mistakes.label==0].head(3),mistakes[mistakes.label==1].head(2)])
    if len(chosen)<5: chosen=pd.concat([chosen,mistakes.drop(chosen.index).head(5-len(chosen))])
    chosen=chosen.copy(); chosen['reason_hypothesis']=[hypothesis(u,y) for u,y in zip(chosen.url,chosen.label)]
    chosen[['url','cnn_score','prediction','label','reason_hypothesis']].to_csv(ROOT/'reports/five_failures.csv',index=False)
    # Small showcase sampled before looking at model outputs: not a performance estimate.
    demo=pd.concat([df[df.label==0].sample(2,random_state=42),df[df.label==1].sample(2,random_state=42)]).sample(frac=1,random_state=42)
    (ROOT/'demo/challenge.json').write_text(json.dumps(demo[['url','label']].to_dict('records'),indent=2))
    diagnostics={}
    for scheme in ['http://','https://']:
        part=df[df.url.str.startswith(scheme)]
        diagnostics[scheme]={'rows':len(part),'phishing_fraction':float(part.label.mean()),'cnn_accuracy':float((part.prediction==part.label).mean())}
    diagnostics['warning']='Check source shortcuts; scheme-stratified results do not prove external generalization.'
    (ROOT/'reports/diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
    print(json.dumps(result,indent=2)); print(json.dumps(diagnostics,indent=2))
if __name__=='__main__': main()
