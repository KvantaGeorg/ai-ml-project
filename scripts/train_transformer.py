"""Train the hostname transformer on the same 60k rows as the CNN and baseline. Selects the epoch by validation F1."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import argparse, json, random, time
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split
from src.preprocessing import model_texts
from src.transformer import HostTransformer, encode_hosts, MAX_LEN

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser(); p.add_argument('--epochs', type=int, default=8); p.add_argument('--max-train', type=int, default=60000)
    a = p.parse_args()
    torch.manual_seed(42); np.random.seed(42); random.seed(42); torch.set_num_threads(8)
    train = pd.read_csv(ROOT / 'data/processed/train.csv'); val = pd.read_csv(ROOT / 'data/processed/val.csv')
    if len(train) > a.max_train:
        train, _ = train_test_split(train, train_size=a.max_train, stratify=train.label, random_state=42)
    tt, vt = model_texts(train.url), model_texts(val.url)
    truncated = float(np.mean([len(t.encode()) > MAX_LEN for t in tt]))
    x = torch.from_numpy(encode_hosts(tt)); y = torch.tensor(train.label.values, dtype=torch.float32)
    vx = torch.from_numpy(encode_hosts(vt))
    loader = DataLoader(TensorDataset(x, y), batch_size=256, shuffle=True)
    model = HostTransformer()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=.01)
    steps = a.epochs * len(loader)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps, pct_start=.1)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    best, stale, hist, t0 = -1, 0, [], time.time()
    for epoch in range(a.epochs):
        model.train(); total = 0
        for xb, yb in loader:
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); total += loss.item() * len(xb)
        model.eval()
        with torch.no_grad():
            probs = torch.cat([torch.sigmoid(model(b)) for b in vx.split(1024)]).numpy()
        f1 = f1_score(val.label, probs >= .5)
        row = {'epoch': epoch + 1, 'train_loss': total / len(train), 'validation_f1': f1, 'elapsed_seconds': time.time() - t0}
        hist.append(row); print(json.dumps(row), flush=True)
        if f1 > best:
            best, stale = f1, 0
            torch.save(model.state_dict(), ROOT / 'model/transformer.pt')
        else:
            stale += 1
            if stale >= 3: break
    params = sum(p.numel() for p in model.parameters())
    cfg = {'architecture': 'byte transformer: Embedding(257,64)+learned positions(64), 2 pre-norm blocks (4 heads, FFN 128, GELU), masked mean pool, Linear(1)',
           'max_bytes': MAX_LEN, 'hostnames_truncated_fraction': truncated, 'parameters': params,
           'epochs_completed': len(hist), 'best_validation_f1': best, 'training_rows': len(train), 'seed': 42,
           'preprocessing': 'same as CNN: hostname and port only, no leading www'}
    (ROOT / 'model/transformer_config.json').write_text(json.dumps(cfg, indent=2))
    (ROOT / 'reports/transformer_history.json').write_text(json.dumps(hist, indent=2))
    print(json.dumps(cfg, indent=2))


if __name__ == '__main__':
    main()
