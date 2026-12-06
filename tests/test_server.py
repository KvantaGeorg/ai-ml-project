import pytest
from starlette.testclient import TestClient
from server import app
from src.qr import decode_qr
@pytest.fixture(scope='module')
def client():
    with TestClient(app) as c:yield c

def test_predict(client):
    r=client.post('/api/predict',json={'url':'https://example.com'})
    assert r.status_code==200
    assert r.json()['domain']=='example.com'
    assert 0<=r.json()['cnn_score']<=1

@pytest.mark.parametrize('body',[{},[],{'url':123},{'url':'javascript:alert(1)'},{'url':'https://x.com/'+('x'*300)}])
def test_bad_request(client,body):
    assert client.post('/api/predict',json=body).status_code==400

def test_oversize(client):
    assert client.post('/api/predict',content=b'x'*17000).status_code==413

def test_no_private_files(client):
    assert client.get('/model/cnn.pt').status_code==404
    assert client.get('/.git/config').status_code==404

def test_share_qr(client):
    url='https://example.com/?scan=1'
    r=client.get('/api/share-qr',params={'url':url})
    assert decode_qr(r.content)==[url]
    assert client.get('/api/share-qr',params={'url':'file:///etc/passwd'}).status_code==400

def test_evidence_and_policy(client):
    assert len(client.get('/api/evidence').json()['failures'])==5
    r=client.get('/')
    assert "camera=(self)" in r.headers['permissions-policy']
    assert 'Scan QR code' in r.text
