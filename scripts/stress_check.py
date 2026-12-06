from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import pandas as pd
from src.predict import load_models,predict
ROOT=Path(__file__).resolve().parents[1]
models=load_models()
# Known demonstration domains and transformations; no URLs are requested.
urls=['https://example.com','https://www.example.com/','http://example.com',
      'https://example.com/login','https://example.com/account/verify',
      'https://www.wikipedia.org','https://en.wikipedia.org/wiki/Machine_learning',
      'https://docs.python.org/3/library/urllib.parse.html']
rows=[predict(u,models) for u in urls]
pd.DataFrame(rows).to_csv(ROOT/'reports/stress_checks.csv',index=False)
assert abs(rows[0]['cnn_score']-rows[1]['cnn_score'])<1e-6
assert abs(rows[0]['baseline_score']-rows[2]['baseline_score'])<1e-6
assert abs(rows[0]['cnn_score']-rows[4]['cnn_score'])<1e-6
print(pd.DataFrame(rows)[['url','cnn_score','baseline_score']].to_string(index=False))
