"""Download the "Wrong result?" answers from Upstash Redis into data/raw/feedback.jsonl (all answers, one per line).
Needs the database URL and token in the environment: KV_REST_API_URL / KV_REST_API_TOKEN from Vercel
(project scn -> Storage -> scn-feedback), or UPSTASH_REDIS_REST_URL / UPSTASH_REDIS_REST_TOKEN.
These are user reports, not labels: run scripts/curate_feedback.py next."""
import json, os, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
env = lambda *k: next(os.environ[x] for x in k if os.environ.get(x))
url, token = env('KV_REST_API_URL', 'UPSTASH_REDIS_REST_URL').rstrip('/'), env('KV_REST_API_TOKEN', 'UPSTASH_REDIS_REST_TOKEN')
req = urllib.request.Request(url + '/lrange/scn:feedback/0/-1', headers={'Authorization': 'Bearer ' + token})
rows = [json.loads(x) for x in json.load(urllib.request.urlopen(req, timeout=20))['result']]
rows = [r for r in rows if r.get('model') != 'selftest']  # deployment checks, not user answers
out = ROOT / 'data/raw/feedback.jsonl'
out.write_text(''.join(json.dumps(r) + '\n' for r in rows))
print(len(rows), 'answers,', len({r['host'] for r in rows}), 'sites ->', out)
