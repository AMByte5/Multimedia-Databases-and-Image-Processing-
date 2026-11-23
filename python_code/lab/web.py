"""Small server-rendered interface for ingestion, diagnosis, retrieval and lineage."""
from pathlib import Path
from html import escape as e
from urllib.parse import urlparse,parse_qs
from io import BytesIO
import json,os,threading
import numpy as np
from PIL import Image,ImageOps
from .store import Store
from .engine import Engine
from .vision import descriptor,PIPELINES

_lock=threading.RLock();_store=None
ROOT=Path(__file__).resolve().parents[1]

def store():
    global _store
    if _store is None:_store=Store(Path(os.environ.get('LAB_DATA',str(ROOT/'data'))))
    return _store

def engine(app):return Engine(store(),app.scorer(),app.load_attacks())
def image_bytes(data):
    with Image.open(BytesIO(data))as im:
        if im.width*im.height>24_000_000:raise ValueError('Image is too large.')
        return np.array(ImageOps.exif_transpose(im).convert('RGB'))

STYLE='''*{box-sizing:border-box}body{margin:0;background:#f3f6f1;color:#17342f;font:16px Arial,sans-serif}main{max-width:1000px;margin:auto;padding:24px}nav{display:flex;gap:18px;padding:16px 0;border-bottom:1px solid #cbd9ce}a{color:#17644d}h1{font-size:36px;margin:28px 0 12px}h2{font-size:22px}p{line-height:1.5}.panel{background:white;border:1px solid #d4dfd6;border-radius:8px;padding:20px;margin:18px 0}input,select,button{font:inherit;padding:12px;margin:8px 0;width:100%;border:1px solid #bed0c2;border-radius:5px}button{background:#17342f;color:white;cursor:pointer}input[type=checkbox]{width:auto}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px}.card{background:white;border:1px solid #d4dfd6;padding:12px;border-radius:6px}.card img{width:100%;height:180px;object-fit:contain}.heroimg{width:100%;max-height:350px;object-fit:contain;background:white}small{color:#526d61}.badge{display:inline-block;background:#daeade;padding:6px;border-radius:5px}.flag{background:#ffe2d5}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}table{width:100%;border-collapse:collapse;font-size:14px}td,th{text-align:left;padding:7px;border-bottom:1px solid #ddd}.inline{display:inline}.cols{display:grid;grid-template-columns:1fr 1fr;gap:18px}@media(max-width:640px){main{padding:16px}.cols{grid-template-columns:1fr}h1{font-size:29px}.grid{grid-template-columns:1fr 1fr}.card img{height:140px}}'''

def layout(title,body):
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{e(title)} - Image Lab</title><style>{STYLE}</style><main><nav><b>IMAGE LAB</b><a href="/lab">Collection</a><a href="/lab/search">Retrieve</a><a href="/attack">Advanced attacks</a></nav><h1>{e(title)}</h1>{body}<p><small>Group 09. Scores are model confidence. Diagnosis is an experimental multi-signal decision.</small></p></main></html>'''

def cards(rows):
    return '<div class="grid">'+''.join(f'''<article class="card"><a href="/lab/record/{r['id']}"><img src="/lab/image/{r['id']}" alt="{e(r['label'])}"><b>{e(r['label'])}</b></a><p>{e(r['role'])} <span class="badge">{e(r['status'])}</span></p><small>YOLO: {e(r['detected_label'])} {r['confidence']:.1%}{f" · distance {r['distance']:.3f}"if 'distance'in r else ''}</small></article>'''for r in rows)+'</div>'

def collection(query):
    status=query.get('status',[''])[0];label=query.get('label',[''])[0]
    rows=store().list(status=status or None,label=label or None)
    return layout('Multimedia collection',f'''<p>{len(rows)} records. Each image keeps its parent, target reference, detector output and operation log.</p>
    <details class="panel" open><summary><b>Ingest images</b></summary><form action="/lab/ingest" method="post" enctype="multipart/form-data"><label>Image<input name="image" type="file" accept="image/*" required></label><label>Optional semantic label<input name="label" placeholder="e.g. car"></label><label><input name="trusted" type="checkbox" value="1"> I verified this as a clean reference image</label><button>Ingest image</button></form>
    <form action="/lab/seed" method="post"><button>Ingest demonstration collection</button></form><small>Imports only the selected report examples and target references. No model weights or full dataset.</small></details>
    <form method="get" class="panel"><label>Text label<input name="label" value="{e(label)}"></label><label>Status<select name="status"><option value="">All statuses</option>{''.join(f'<option {"selected"if status==s else ""}>{s}</option>'for s in ['clean','poisoned','restored','flagged','unverified'])}</select></label><button>Filter collection</button></form>{cards(rows)}''')

def record_page(id,notice=''):
    r=store().get(id);d=r['diagnosis'];metrics=r['metrics']
    text=f'''<p>{e(notice)}</p><span class="badge {'flag'if r['status']=='flagged'else ''}">{e(r['status'])}</span><p>Detected: <b>{e(r['detected_label'])} {r['confidence']:.1%}</b></p><img class="heroimg" src="/lab/image/{id}" alt="Raw image">
    <form action="/lab/diagnose" method="post"><input type="hidden" name="id" value="{id}"><button>Diagnose image</button></form>'''
    if d:
        text+=f'''<section class="panel"><h2>{'Adversarial anomaly flagged'if d['flagged']else 'No anomaly detected'if d['decision']=='no_anomaly'else 'Insufficient evidence'}</h2><p>Visual neighbors: <b>{e(d['visual_label']or 'no close reference')}</b>. Detector: <b>{e(d['detector_label'])}</b>.</p><p>Label after mild blur: {e(d['blur_label'])} ({d['blur_confidence']:.1%}). High-frequency signal: {'elevated'if d['high_frequency_elevated']else 'not elevated'}.</p><details><summary>Decision signals and rule</summary><pre>{e(json.dumps(d,indent=2))}</pre></details></section>'''
    if metrics:
        text+=f'''<p>PSNR: {'infinite (identical)'if metrics.get('psnr_infinite')else format(metrics.get('psnr_db',0),'.2f')+' dB'} · SSIM: {metrics.get('ssim',0):.4f} · Maximum RGB change: {metrics.get('max_rgb_change',0)}</p>'''
        recovery=metrics.get('matched_recovery',[])
        if recovery:text+='<table><tr><th>Original class</th><th>Before</th><th>Repaired</th></tr>'+''.join(f"<tr><td>{e(x['class_name'])}</td><td>{x['before']:.3f}</td><td>{x['after']:.3f}</td></tr>"for x in recovery)+'</table>'
    text+=f'''<div class="cols"><section class="panel"><h2>Targeted attack</h2><p>Search by target text, then select a real indexed reference.</p><form action="/lab/targets" method="get"><input type="hidden" name="source" value="{id}"><label>Target object<input name="label" placeholder="e.g. zebra" required></label><button>Find target references</button></form></section>
    <section class="panel"><h2>De-poison / restore</h2><form action="/lab/restore" method="post"><input type="hidden" name="id" value="{id}"><label>Pipeline<select name="pipeline">{''.join(f'<option value="{x}" {"selected"if x=="jpeg_75"else ""}>{x}</option>'for x in PIPELINES)}</select></label><button>Restore image</button></form></section></div>'''
    if r['reference_id']:
        target=store().get(r['reference_id'])
        text+=f'<p>Selected target reference: <a href="/lab/record/{target["id"]}">{e(target["label"])}</a></p>'
    text+=f'<p><a href="/lab/search?source={id}">Retrieve visually similar records</a></p>'
    chain=store().lineage(id)
    text+='<section class="panel"><h2>Image lineage</h2>'+''.join(f'<p><a href="/lab/record/{x["id"]}">{e(x["role"])}: {e(x["label"])}</a> ({x["created_at"]})</p>'for x in chain)+'</section>'
    artifacts=store().files/id
    if artifacts.is_dir():text+='<h2>Contour intermediates</h2><div class="grid">'+''.join(f'<article class="card"><img src="/lab/artifact/{id}/{p.name}"><p>{e(p.stem)}</p></article>'for p in sorted(artifacts.glob('*.png')))+'</div>'
    text+=f'''<details class="panel"><summary>Attack metadata, ordered filter log and audit trail</summary><pre>{e(json.dumps(dict(attack=r['attack'],filter_log=r['filter_log'],detections=r['detections'],events=store().audit(id)),indent=2))}</pre></details>'''
    return layout(r['label'].capitalize()+' experiment',text)

def targets(query):
    source=query.get('source',[''])[0];label=query.get('label',[''])[0]
    store().get(source)
    rows=store().search(text=label,trusted_only=True,limit=12)
    body=f'<p>Target text: <b>{e(label)}</b>. Select one indexed clean reference as the target guide.</p>'
    if not rows:body+='<p>No indexed clean reference matches that label. Ingest a verified reference first. Use a COCO class recognized by YOLO.</p>'
    for r in rows:
        body+=f'''<section class="panel"><img class="heroimg" src="/lab/image/{r['id']}"><h2>{e(r['label'])}</h2><form action="/lab/attack" method="post"><input type="hidden" name="id" value="{e(source)}"><input type="hidden" name="reference_id" value="{r['id']}"><label>Attack<select name="method"><option value="pgd">Targeted PGD</option><option value="fgsm">Targeted FGSM</option></select></label><label>Epsilon (RGB levels)<input name="epsilon" type="number" min="1" max="64" value="8"></label><label>Iterations<input name="iterations" type="number" min="1" max="100" value="40"></label><button>Use this reference and attack</button></form></section>'''
    return layout('Choose a target reference',body)

def seed(app):
    if store().list():return
    manifest=json.loads((ROOT/'collection.json').read_text())
    eng=engine(app);mapping={}
    for row in manifest['references']:
        rgb=image_bytes((ROOT.parent/'images'/row['file']).read_bytes())
        mapping[row['label']]=eng.ingest(rgb,row['label'],True)['id']
    for ex in json.loads((ROOT/'examples.json').read_text()):
        label=ex['original_object'];source=mapping[label]
        rgb=image_bytes((ROOT.parent/'images'/ex['images']['attacked']).read_bytes())
        store().add(rgb,app.scorer().predict(rgb)[1],role='poisoned',parent_id=source,label=label,attack=ex['recorded_attack'])

def get(path,app):
    parsed=urlparse(path);p=parsed.path;q=parse_qs(parsed.query)
    if p=='/lab':return collection(q)
    if p=='/lab/targets':return targets(q)
    if p=='/lab/search':
        text=q.get('label',[''])[0];source=q.get('source',[''])[0]
        rows=store().search(vector=store().get(source)['descriptor']if source else None,text=text or None,limit=12)if text or source else []
        return layout('Content-based retrieval',f'''<form method="get" class="panel"><label>Search by text label<input name="label" value="{e(text)}"></label><button>Search labels</button></form><form action="/lab/search-image" method="post" enctype="multipart/form-data" class="panel"><label>Query by image<input type="file" name="image" accept="image/*" required></label><button>Find visually similar images</button></form><p>HSV joint histogram (8 x 4 x 4 bins, weight 0.8) plus 16 gradient-orientation bins (weight 0.2). Hellinger distance: lower is closer.</p>{cards(rows)}''')
    if p.startswith('/lab/record/'):return record_page(p.split('/')[-1])
    return None

def post(path,values,app):
    with _lock:
        eng=engine(app)
        if path=='/lab/seed':seed(app);return collection({})
        if path=='/lab/ingest':
            r=eng.ingest(image_bytes(values['image']),values.get('label'),values.get('trusted')=='1');return record_page(r['id'],'Image ingested with descriptor and detector metadata.')
        if path=='/lab/diagnose':eng.diagnose(values['id']);return record_page(values['id'])
        if path=='/lab/targets':return targets({k:[v]for k,v in values.items()})
        if path=='/lab/attack':
            r=eng.attack(values['id'],values['reference_id'],float(values.get('epsilon',8)),int(values.get('iterations',40)),values.get('method','pgd'))
            return record_page(r['id'],'Attack saved. Target reached.'if r['attack']['targeted_success']else 'Attack saved. Target NOT reached at the chosen budget; see metrics and logs.')
        if path=='/lab/restore':
            r=eng.restore(values['id'],values.get('pipeline','jpeg_75'));return record_page(r['id'],'Restored image linked to its poisoned parent. Operations are logged below.')
        if path=='/lab/search-image':return layout('Visual retrieval results',cards(store().search(vector=descriptor(image_bytes(values['image'])),limit=12)))
        raise ValueError('Unknown collection action.')
