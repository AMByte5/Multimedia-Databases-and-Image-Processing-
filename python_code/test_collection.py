import os,sys,threading,urllib.request,urllib.parse,json,re
from pathlib import Path
import uuid
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root),str(root/'defense')]
os.environ['LAB_DATA']=str(root/'generated'/('http-check-'+uuid.uuid4().hex))
import app
from lab import web
server=app.ThreadingHTTPServer(('127.0.0.1',0),app.H);threading.Thread(target=server.serve_forever,daemon=True).start()
base=f'http://127.0.0.1:{server.server_port}'
def get(p):return urllib.request.urlopen(base+p).read().decode()
def post(p,fields):return urllib.request.urlopen(base+p,data=urllib.parse.urlencode(fields).encode()).read().decode()
try:
 assert 'Multimedia collection'in get('/')
 assert '9 records'in post('/lab/seed',{})
 records=web.store().list();original=next(r for r in records if r['trusted']and r['label']=='car')
 attacked=next(r for r in records if r['role']=='poisoned'and r['label']=='car')
 assert 'Find target references'in get('/lab/record/'+original['id'])
 assert 'person'in get('/lab/targets?source='+original['id']+'&label=person')
 assert 'Adversarial anomaly flagged'in post('/lab/diagnose',{'id':attacked['id']})
 assert 'Contour intermediates'in post('/lab/restore',{'id':attacked['id'],'pipeline':'contour'})
 assert 'car'in get('/lab/search?label=car')
 assert 'distance'in get('/lab/search?source='+attacked['id'])
 # Valid multipart image ingestion through the real HTTP handler.
 image=root.parent/'images/car_0.95.png';boundary='ingestion-check'
 body=f'--{boundary}\r\nContent-Disposition: form-data; name="image"; filename="car.png"\r\nContent-Type: image/png\r\n\r\n'.encode()+image.read_bytes()+f'\r\n--{boundary}--\r\n'.encode()
 response=urllib.request.urlopen(urllib.request.Request(base+'/lab/ingest',data=body,headers={'Content-Type':f'multipart/form-data; boundary={boundary}'})).read().decode()
 assert 'Image ingested'in response
 print('HTTP ingestion, target reference search, diagnosis, contour repair, retrieval and lineage passed.')
finally:server.shutdown();server.server_close()
