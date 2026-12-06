from pathlib import Path
from streamlit.testing.v1 import AppTest
ROOT=Path(__file__).resolve().parents[1]

def test_app_starts():
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    assert not app.exception
    assert app.title[0].value=='Look before you open.'

def test_url_validation():
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    app.radio[0].set_value('Paste URL').run()
    app.text_input[0].set_value('javascript:alert(1)')
    next(b for b in app.button if b.label=='Check address').click().run()
    assert not app.exception
    assert len(app.warning)>0

def test_trained_prediction_when_ready():
    if not (ROOT/'model/config.json').exists():
        import pytest
        pytest.skip('training not complete')
    app=AppTest.from_file(str(ROOT/'app.py')).run(timeout=30)
    app.radio[0].set_value('Paste URL').run()
    app.text_input[0].set_value('https://example.com')
    next(b for b in app.button if b.label=='Check address').click().run(timeout=30)
    assert not app.exception
    assert len(app.metric)==2
