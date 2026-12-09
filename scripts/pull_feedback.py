"""Download the "Wrong result?" answers from Upstash Redis into data/raw/feedback.jsonl (deduplicated by host+label).
Needs UPSTASH_REDIS_REST_URL and UPSTASH_REDIS_REST_TOKEN in the environment (the same values as in Vercel).
These are user reports, not verified labels: review them (or check them against phishing feeds) before training."""
import json, os, urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
url, token = os.environ['UPSTASH_REDIS_REST_URL'].rstrip('/'), os.environ['UPSTASH_REDIS_REST_TOKEN']
req = urllib.request.Request(url + '/lrange/scn:feedback/0/-1', headers={'Authorization': 'Bearer ' + token})
rows = [json.loads(x) for x in json.load(urllib.request.urlopen(req, timeout=20))['result']]
out, seen = ROOT / 'data/raw/feedback.jsonl', set()
with open(out, 'w') as f:
    for r in rows:
        if (r['host'], r['label']) not in seen:
            seen.add((r['host'], r['label'])); f.write(json.dumps(r) + '\n')
print(len(rows), 'answers,', len(seen), 'unique host/label pairs ->', out)
