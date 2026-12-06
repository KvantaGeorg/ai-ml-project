import io
import pytest
import qrcode
from src.preprocessing import parse_url, encode_urls
from src.qr import decode_qr

def test_domain_deception():
    assert parse_url('https://university.example.verify-account.com/login')['domain']=='verify-account.com'

def test_multilevel_suffix():
    assert parse_url('https://login.example.co.uk/a')['domain']=='example.co.uk'

def test_private_suffix():
    assert parse_url('https://student.github.io')['domain']=='student.github.io'

@pytest.mark.parametrize('url',['javascript:alert(1)','file:///etc/passwd','https://user:pass@example.com','https://example.com:bad','https://example.com/a\nb',''])
def test_reject_unsupported(url):
    with pytest.raises(ValueError): parse_url(url)

def test_encoding():
    assert encode_urls(['https://a.com'])[0,0]==98
    assert encode_urls(['https://a.com'])[0,5]==0

def test_long_url():
    assert parse_url('https://example.com/'+ 'x'*300)['too_long']

def test_qr_roundtrip():
    out=io.BytesIO(); qrcode.make('https://example.com').save(out,format='PNG')
    assert decode_qr(out.getvalue())==['https://example.com']

def test_invalid_image():
    with pytest.raises(ValueError): decode_qr(b'not an image')


def test_scheme_www_invariance():
    from src.preprocessing import model_text
    assert model_text('https://www.example.com/') == model_text('http://example.com')

def test_qr_rotated():
    out=io.BytesIO()
    qrcode.make('https://example.com').rotate(90,expand=True).save(out,format='PNG')
    assert decode_qr(out.getvalue())==['https://example.com']

def test_blank_image():
    from PIL import Image
    out=io.BytesIO(); Image.new('RGB',(200,200),'white').save(out,format='PNG')
    with pytest.raises(ValueError,match='No readable QR'): decode_qr(out.getvalue())

def test_non_url_qr_is_not_executed():
    out=io.BytesIO(); qrcode.make('WIFI:T:WPA;S:demo;P:password;;').save(out,format='PNG')
    text=decode_qr(out.getvalue())[0]
    with pytest.raises(ValueError): parse_url(text)


def test_path_does_not_create_spurious_phishing_signal():
    from src.preprocessing import model_text
    assert model_text('https://example.com') == model_text('https://example.com/account/verify?token=123')
