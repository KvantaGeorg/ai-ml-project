"""Shared, offline URL parsing. Never requests the submitted destination."""
import ipaddress
import re
from urllib.parse import urlsplit, urlunsplit
import tldextract

extract = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=True)
MAX_BYTES = 256

def parse_url(raw):
    value = raw.strip()
    if not value or len(value) > 8192 or re.search(r'[\s\x00-\x1f\x7f]', value):
        raise ValueError('Enter one URL without spaces or control characters.')
    if '://' not in value:
        value = 'https://' + value
    p = urlsplit(value)
    if p.scheme.lower() not in ('http', 'https') or not p.hostname:
        raise ValueError('Only HTTP and HTTPS web addresses are supported.')
    if p.username is not None or p.password is not None:
        raise ValueError('URLs containing embedded credentials are not supported.')
    host = p.hostname.encode('idna').decode('ascii').lower()
    port = p.port
    try:
        ipaddress.ip_address(host)
        domain = host
        ip = True
    except ValueError:
        if '.' not in host or not re.fullmatch(r'[a-z0-9.-]+', host):
            raise ValueError('Enter a valid public-style hostname.')
        if any(not x or len(x) > 63 or x.startswith('-') or x.endswith('-') for x in host.split('.')):
            raise ValueError('Invalid hostname.')
        domain = extract(host).top_domain_under_public_suffix or host
        ip = False
    netloc = '[' + host + ']' if ':' in host else host
    if port is not None:
        netloc += ':' + str(port)
    normalized = urlunsplit((p.scheme.lower(), netloc, p.path, p.query, p.fragment))
    return {'url': normalized, 'host': host, 'domain': domain, 'is_ip': ip,
            'too_long': len(normalized.encode('utf-8')) > MAX_BYTES}

def encode_urls(urls):
    import numpy as np
    out = np.zeros((len(urls), MAX_BYTES), dtype=np.int64)
    for i, url in enumerate(urls):
        encoded = list(model_text(url).encode('utf-8')[:MAX_BYTES])
        out[i, :len(encoded)] = np.array(encoded, dtype=np.int64) + 1
    return out


def model_text(url):
    """Remove two confirmed collection shortcuts, identically in train and app."""
    p = urlsplit(url)
    host = p.netloc
    if host.startswith('www.'):
        host = host[4:]
    return host

def model_texts(urls):
    return [model_text(u) for u in urls]
