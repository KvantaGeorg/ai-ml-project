from pathlib import Path
import joblib
import torch
from src.cnn import URLCNN
from src.preprocessing import encode_urls, parse_url
ROOT=Path(__file__).resolve().parents[1]

def load_models():
    torch.set_num_threads(2)
    model=URLCNN()
    model.load_state_dict(torch.load(ROOT/'model/cnn.pt',map_location='cpu',weights_only=True))
    model.eval()
    return model,joblib.load(ROOT/'model/baseline.joblib')

def predict(raw, models):
    info=parse_url(raw)
    if info['too_long']:
        raise ValueError('This URL exceeds the 256-byte model limit. No prediction was made.')
    cnn,baseline=models
    with torch.inference_mode():
        score=float(torch.sigmoid(cnn(torch.from_numpy(encode_urls([info['url']]))))[0])
    return {**info,'cnn_score':score,'baseline_score':float(baseline.predict_proba([info['url']])[0,1])}
