from pathlib import Path
import json
import qrcode
ROOT=Path(__file__).resolve().parents[1]
qrcode.make('https://example.com').save(ROOT/'demo/example.png')
manifest=ROOT/'demo/challenge.json'
if manifest.exists():
    for i,item in enumerate(json.loads(manifest.read_text())):
        qrcode.make(item['url']).save(ROOT/f'demo/challenge_{i+1}.png')
print('QR images generated. Historical challenge URLs are for in-app scanning only; do not visit.')
