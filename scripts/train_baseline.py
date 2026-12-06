from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from src.preprocessing import model_texts
from sklearn.preprocessing import FunctionTransformer
import json, time
import pandas as pd
import joblib
from sklearn.pipeline import make_pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
ROOT = Path(__file__).resolve().parents[1]
if __name__ == '__main__':
    start = time.time()
    train = pd.read_csv(ROOT / 'data/processed/train.csv')
    from sklearn.model_selection import train_test_split
    if len(train)>60000:
        train,_=train_test_split(train,train_size=60000,stratify=train.label,random_state=42)
    val = pd.read_csv(ROOT / 'data/processed/val.csv')
    model = make_pipeline(FunctionTransformer(model_texts), TfidfVectorizer(analyzer='char', ngram_range=(3,5), max_features=60000, sublinear_tf=True, lowercase=False),
                          LogisticRegression(max_iter=300, C=2, solver='liblinear', random_state=42))
    model.fit(train.url, train.label)
    joblib.dump(model, ROOT / 'model/baseline.joblib', compress=3)
    result = {'validation_f1': f1_score(val.label, model.predict(val.url)), 'seconds': time.time()-start,
              'training_rows':len(train), 'preprocessing':'hostname and port only; no leading www', 'threshold': .5, 'max_features': 60000, 'ngram_range': [3,5]}
    (ROOT / 'reports/baseline_training.json').write_text(json.dumps(result, indent=2))
    print(result, flush=True)
