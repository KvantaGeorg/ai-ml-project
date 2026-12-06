"""Mobile-first web app. Never fetches submitted URLs. No LLM integration."""
from contextlib import asynccontextmanager
from pathlib import Path
import csv, io, json, os
import qrcode
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, Response
from starlette.routing import Route, Mount
from starlette.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
from src.predict import load_models, predict
ROOT=Path(__file__).resolve().parent
@asynccontextmanager
async def lifespan(app):
    app.state.models=load_models()
    yield
async def home(request):return FileResponse(ROOT/'web/index.html')
async def health(request):return JSONResponse({'status':'ok'})
async def prediction(request:Request):
    # The model accepts at most 8192 input characters; bound streamed requests too.
    raw=bytearray()
    async for chunk in request.stream():
        raw.extend(chunk)
        if len(raw)>16384:return JSONResponse({'error':'Request too large.'},status_code=413)
    try:
        data=json.loads(raw)
        if not isinstance(data,dict) or not isinstance(data.get('url'),str):raise ValueError('Provide a web address.')
        result=await run_in_threadpool(predict,data['url'],request.app.state.models)
        return JSONResponse(result,headers={'Cache-Control':'no-store'})
    except (ValueError,UnicodeError) as e:return JSONResponse({'error':str(e)},status_code=400)
async def evidence(request):
    return JSONResponse({'metrics':json.loads((ROOT/'reports/metrics.json').read_text()),'failures':list(csv.DictReader((ROOT/'reports/five_failures.csv').open()))})
async def phone(request):
    link=os.environ.get('LINKLENS_PUBLIC_URL','')
    path=ROOT/'.public-url'
    if not link and path.exists():link=path.read_text().strip()
    return JSONResponse({'url':link.rstrip('/')+'/?scan=1' if link else None},headers={'Cache-Control':'no-store'})
async def share_qr(request):
    url=request.query_params.get('url','')
    if not url.startswith('https://') or len(url)>1024:return Response('HTTPS link required',status_code=400)
    image=await run_in_threadpool(qrcode.make,url)
    out=io.BytesIO();image.save(out,format='PNG');return Response(out.getvalue(),media_type='image/png')
app=Starlette(lifespan=lifespan,routes=[Route('/',home),Route('/health',health),Route('/api/predict',prediction,methods=['POST']),Route('/api/evidence',evidence),Route('/api/phone',phone),Route('/api/share-qr',share_qr),Mount('/static',app=StaticFiles(directory=ROOT/'web'))])
async def headers(request,call_next):
    response=await call_next(request)
    response.headers['X-Content-Type-Options']='nosniff'
    response.headers['Referrer-Policy']='no-referrer'
    response.headers['Permissions-Policy']='camera=(self), microphone=(), geolocation=()'
    response.headers['Content-Security-Policy']="default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' blob: data:; media-src 'self' blob:; connect-src 'self'; font-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'"
    return response

from starlette.middleware.base import BaseHTTPMiddleware
app.add_middleware(BaseHTTPMiddleware, dispatch=headers)
