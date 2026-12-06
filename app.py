from pathlib import Path
import json
import pandas as pd
import streamlit as st
from src.qr import decode_qr
from src.preprocessing import parse_url
from src.predict import load_models, predict
ROOT=Path(__file__).resolve().parent
st.set_page_config(page_title='LinkLens | Look before you open',page_icon='◈',layout='wide')
st.markdown('''<style>
.block-container{max-width:1080px;padding-top:2.5rem}
h1{letter-spacing:-.05em!important;font-size:3.8rem!important}
[data-testid="stMetric"]{border:1px solid #293345;border-radius:12px;padding:18px}
</style>''',unsafe_allow_html=True)
st.caption('LINKLENS / STUDENT ML LAB')
st.title('Look before you open.')
st.write('Reveal the link inside a QR code. Check its hostname before deciding what to do next.')
scan,evidence,challenge=st.tabs(['Scan & check','Model evidence','Human vs model'])
@st.cache_resource
def models(checkpoint_stamp): return load_models()

def show_result(raw):
    try: info=parse_url(raw)
    except (ValueError,UnicodeError) as e:
        st.warning(str(e)); return
    st.caption('DECODED ADDRESS · displayed as text, never opened')
    st.code(info['url'],language=None)
    st.caption('REGISTRABLE DOMAIN / PRIVATE HOSTING TENANT')
    st.code(info['domain'],language=None)
    st.caption('Domain extraction uses public suffix rules. For unknown suffixes, the full host is shown. This is not an AI explanation.')
    if info['too_long']:
        st.warning('Outside model scope: URL exceeds 256 bytes. No prediction made.'); return
    if not (ROOT/'model/config.json').exists() or not (ROOT/'model/cnn.pt').exists() or not (ROOT/'model/baseline.joblib').exists():
        st.info('QR decoding is ready. Models are still being trained.'); return
    try: result=predict(raw,models((ROOT/'model/cnn.pt').stat().st_mtime_ns))
    except (ValueError,UnicodeError) as e:
        st.warning(str(e)); return
    flagged=result['cnn_score']>=.5
    if flagged: st.warning('Suspicious hostname pattern. Verify the destination independently.')
    else: st.info('No strong hostname pattern detected. This does not establish that the site is safe.')
    a,b=st.columns(2)
    a.metric('CNN phishing score',f"{result['cnn_score']:.3f}")
    b.metric('Logistic regression score',f"{result['baseline_score']:.3f}")
    st.caption('Scores are model outputs, not calibrated probabilities. Decision threshold: 0.5.')
    with st.expander('What this check can and cannot tell you'):
        st.write('Our byte-level CNN was trained from scratch on hostnames from labelled URLs. Paths, queries, protocol and leading www are excluded to reduce confirmed dataset shortcuts. It cannot detect malicious paths on otherwise legitimate hosts. It does not inspect a webpage, follow redirects or check a live reputation service. A compromised legitimate site or a shortened URL may conceal risk. Dataset performance is not a guarantee on current websites.')
        st.write('No LLM or API is connected. Site-content analysis is postponed until the core model is reviewed.')

with scan:
    mode=st.radio('Input method',['Upload QR image','Take a photo','Paste URL'],horizontal=True)
    if mode=='Paste URL':
        with st.form('url_form'):
            raw=st.text_input('Website address',placeholder='https://example.com')
            submit=st.form_submit_button('Check address',type='primary')
        if submit: show_result(raw)
    else:
        upload=st.file_uploader('Choose a QR image',type=['png','jpg','jpeg','webp']) if mode=='Upload QR image' else st.camera_input('Photograph a QR code')
        if upload:
            try:
                values=decode_qr(upload.getvalue())
                index=st.selectbox('Detected code',range(len(values)),format_func=lambda i:f'QR {i+1}') if len(values)>1 else 0
                show_result(values[index])
            except ValueError as e: st.warning(str(e))
    st.divider()
    st.caption('Try the scanner with a harmless sample. This example tests decoding, not phishing accuracy.')
    sample=ROOT/'demo/example.png'
    if sample.exists():
        st.image(str(sample),width=150)
        st.download_button('Download sample QR',sample.read_bytes(),'example.png','image/png')
with evidence:
    st.subheader('Results you can inspect')
    report=ROOT/'reports/metrics.json'
    if report.exists() and (ROOT/'model/config.json').exists():
        results=json.loads(report.read_text())
        st.dataframe(pd.DataFrame(results['models']).T, width='stretch')
        st.caption(f"Held-out test: {results['test_rows']:,} URLs. Domain-disjoint split. Positive class: phishing.")
        st.warning('Exploratory historical-dataset evaluation. The test was reused after an earlier full-URL experiment; a fresh external evaluation is still needed. Both models learn from 60,000 training examples and classify hostnames only.')
        matrix=ROOT/'reports/confusion_matrix.png'
        if matrix.exists(): st.image(str(matrix))
        history=ROOT/'reports/cnn_history.json'
        if history.exists():
            h=pd.DataFrame(json.loads(history.read_text())).set_index('epoch')
            st.line_chart(h[['validation_f1']])
        failures=ROOT/'reports/five_failures.csv'
        if failures.exists():
            st.subheader('Five actual CNN mistakes')
            st.dataframe(pd.read_csv(failures),width='stretch')
            st.caption('Reasons are hypotheses, not proven causal explanations. Addresses are historical dataset examples; do not visit them.')
    else: st.info('Training/evaluation in progress. No results are fabricated.')
    stress=ROOT/'reports/stress_checks.csv'
    if stress.exists() and (ROOT/'model/config.json').exists():
        with st.expander('Manual robustness probes and remaining false alarms'):
            st.dataframe(pd.read_csv(stress)[['url','cnn_score','baseline_score']],width='stretch')
            st.write('These are behaviour probes, not a labelled benchmark. CNN still flags some ordinary subdomains, including documentation sites. This prototype is not a production security product.')
    st.markdown('[Dataset: PhiUSIIL, UCI, CC BY 4.0](https://archive.ics.uci.edu/dataset/967/phiusil+phishing+url+dataset)')
with challenge:
    st.subheader('Would you trust this address?')
    manifest=ROOT/'demo/challenge.json'
    if manifest.exists():
        examples=json.loads(manifest.read_text())
        n=st.selectbox('Choose an example',range(len(examples)),format_func=lambda i:f'Example {i+1}')
        item=examples[n]
        st.code(item['url'],language=None)
        st.radio('Your guess',['Looks legitimate','Looks suspicious'],key=f'guess_{n}')
        if st.button('Reveal model and dataset label'):
            show_result(item['url'])
            st.write('Historical dataset label: '+('phishing' if item['label'] else 'legitimate'))
            st.caption('Examples selected from the held-out test set. This small showcase is not a new benchmark.')
    else: st.info('Challenge examples will appear after evaluation.')
