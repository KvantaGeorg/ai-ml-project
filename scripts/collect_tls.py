"""Collect HTTPS certificate facts for the fresh_stack and holdout hosts (the same facts the deep check shows live):
verified handshake?, certificate age in days, issuer organisation.
Only a TLS handshake on port 443 (no HTTP request, no page content). Hosts that resolve to private addresses are skipped.
Cache: data/raw/tls_cache.json  {host: {status: ok|untrusted|no_https|no_dns|private, days, issuer, error}}
Reference: collected on 2026-12-09, two days after the fresh set (2026-12-07). Phishing pages get taken down fast,
so "no answer" is partly a takedown effect: the training script uses only hosts that answered.
"""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ipaddress, json, socket, ssl, time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'data/raw/tls_cache.json'
T = 5


def probe(host):
    try:
        infos = socket.getaddrinfo(host, 443, proto=socket.IPPROTO_TCP)
    except Exception:
        return {'status': 'no_dns'}
    ip = infos[0][4][0]
    if any(not ipaddress.ip_address(i[4][0]).is_global for i in infos):
        return {'status': 'private'}
    ctx = ssl.create_default_context()
    try:
        with socket.create_connection((ip, 443), timeout=T) as s, ctx.wrap_socket(s, server_hostname=host) as t:
            c = t.getpeercert()
        nb = datetime.fromtimestamp(ssl.cert_time_to_seconds(c['notBefore']), timezone.utc)
        issuer = dict(x[0] for x in c.get('issuer', ())).get('organizationName', '')
        return {'status': 'ok', 'days': (datetime.now(timezone.utc) - nb).days, 'issuer': issuer}
    except ssl.SSLCertVerificationError as e:
        return {'status': 'untrusted', 'error': e.verify_message}
    except (ssl.SSLError, OSError) as e:
        return {'status': 'no_https', 'error': type(e).__name__}


def main():
    parts = pd.read_csv(ROOT / 'data/processed/v5_fresh_parts.csv')
    hosts = parts[parts.part.isin(['fresh_stack', 'holdout']) & parts.clean].host.str.lower().unique().tolist()
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}
    todo = [h for h in hosts if h not in cache]
    print(len(hosts), 'hosts,', len(todo), 'to probe'); t0 = time.time()
    with ThreadPoolExecutor(96) as ex:
        for i, (h, r) in enumerate(zip(todo, ex.map(probe, todo))):
            cache[h] = r
            if i % 1000 == 0:
                CACHE.write_text(json.dumps(cache)); print(i, round(time.time() - t0), 's', flush=True)
    CACHE.write_text(json.dumps(cache))
    print(pd.Series([cache[h]['status'] for h in hosts]).value_counts().to_dict())


if __name__ == '__main__':
    main()
