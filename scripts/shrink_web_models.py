"""Store the browser model weights with 4 significant digits (about float16 precision) instead of 6-7.
The JSON format stays the same, so scn/infer.js needs no change. Run after export_web.py; the parity test
(scn/tests/parity.test.js) then checks that the browser still matches Python (no verdict flips)."""
from pathlib import Path
import json, re

ROOT = Path(__file__).resolve().parents[1]
NUM = re.compile(r'-?\d+\.\d+(?:[eE][-+]?\d+)?')


def shrink(path, digits=4):
    src = path.read_text()
    out = NUM.sub(lambda m: (lambda v: '0' if v == 0 else format(v, f'.{digits}g'))(float(m.group())), src)
    json.loads(out)  # still valid JSON
    path.write_text(out)
    return len(src), len(out)


if __name__ == '__main__':
    for f in ['cnn.json', 'transformer.json', 'baseline.json']:
        a, b = shrink(ROOT / 'scn/model' / f)
        print(f'{f}: {a / 1e6:.2f} MB -> {b / 1e6:.2f} MB')
