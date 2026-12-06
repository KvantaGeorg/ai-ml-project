from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json, random, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from src.cnn import URLCNN
from src.preprocessing import encode_urls
ROOT = Path(__file__).resolve().parents[1]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--epochs',type=int,default=5); p.add_argument('--max-train',type=int,default=60000); p.add_argument('--device',default='cpu'); args=p.parse_args()
    torch.manual_seed(42); np.random.seed(42); random.seed(42); torch.set_num_threads(2)
    device=torch.device(args.device)
    train=pd.read_csv(ROOT/'data/processed/train.csv'); val=pd.read_csv(ROOT/'data/processed/val.csv')
    if len(train)>args.max_train:
        from sklearn.model_selection import train_test_split
        train,_=train_test_split(train,train_size=args.max_train,stratify=train.label,random_state=42)
    x=torch.from_numpy(encode_urls(train.url.tolist())); y=torch.tensor(train.label.values,dtype=torch.float32)
    vx=torch.from_numpy(encode_urls(val.url.tolist()))
    loader=DataLoader(TensorDataset(x,y),batch_size=256,shuffle=True)
    model=URLCNN().to(device); opt=torch.optim.Adam(model.parameters(),lr=.001); loss_fn=torch.nn.BCEWithLogitsLoss()
    best=-1; history=[]; start=time.time(); stale=0
    for epoch in range(args.epochs):
        model.train(); total=0
        for xb,yb in loader:
            xb,yb=xb.to(device),yb.to(device); opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward(); opt.step(); total+=loss.item()*len(xb)
        model.eval()
        with torch.no_grad():
            probs=torch.cat([torch.sigmoid(model(b.to(device))).cpu() for b in vx.split(512)]).numpy()
        score=f1_score(val.label,probs>=.5)
        row={'epoch':epoch+1,'train_loss':total/len(train),'validation_f1':score,'elapsed_seconds':time.time()-start}
        history.append(row); print(json.dumps(row),flush=True)
        if score>best:
            best=score; stale=0
            torch.save({k:v.cpu().clone() for k,v in model.state_dict().items()},ROOT/'model/cnn.pt')
        else: stale+=1
        (ROOT/'reports/cnn_history.json').write_text(json.dumps(history,indent=2))
        if stale>=2: break
    config={'architecture':'byte-CNN: Embedding(257,24), Conv(48,k5), MaxPool, Conv(64,k5), GlobalMaxPool, Dense(32), Dropout(.2), Dense(1)',
            'max_bytes':256,'threshold':.5,'seed':42,'parameters':sum(p.numel() for p in model.parameters()),
            'epochs_completed':len(history),'best_validation_f1':best,'training_device':str(device),'label_1':'phishing',
            'preprocessing':'hostname and port only; strip leading www; no path/query/scheme', 'training_rows':len(train),
            'threshold_policy':'fixed 0.5 for both models; no test tuning'}
    (ROOT/'model/config.json').write_text(json.dumps(config,indent=2))
if __name__=='__main__': main()
