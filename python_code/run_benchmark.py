import os,sys,json,csv
from pathlib import Path
import numpy as np
from PIL import Image
root=Path(__file__).resolve().parent
sys.path[:0]=[str(root),str(root/'defense')]
os.environ.setdefault('LAB_DATA',str(root/'generated/benchmark-data'))
import app
from lab import web
from lab.vision import quality,PIPELINES
from evaluation import matched
web.seed(app);eng=web.engine(app);records=web.store().list();refs={r['label']:r for r in records if r['trusted']}
out=root/'generated/benchmark-results';out.mkdir(parents=True,exist_ok=True)
rows=[];sweeps=[]
for source_label,target in [('car','person'),('giraffe','zebra')]:
 for eps in [2,4,8]:
  for method in ['fgsm','pgd']:
   r=eng.attack(refs[source_label]['id'],refs[target]['id'],epsilon=eps,iterations=60,method=method)
   result=dict(source_label=source_label,target_label=target,epsilon=eps,method=method,
               target_confidence=r['attack']['target_confidence_after'],success=r['attack']['targeted_success'],
               gradient_steps=r['attack']['gradient_steps'],**r['metrics'],id=r['id'])
   rows.append(result);print('ATTACK',json.dumps(result),flush=True)
   if eps==8 and method=='pgd':
    for name in PIPELINES:
     repaired=eng.restore(r['id'],name);metrics=repaired['metrics']
     match=next((d for d in metrics['matched_recovery']if d['class_name']==source_label),{})
     sweeps.append(dict(source_label=source_label,epsilon=eps,attack='pgd',pipeline=name,
       source_before=match.get('before',0),source_after=match.get('after',0),recovered=match.get('after',0)>=.5,
       ssim=metrics['ssim'],psnr_db=metrics['psnr_db'],id=repaired['id'],filter_log=repaired['filter_log']))
     print('FILTER',name,sweeps[-1]['source_after'],flush=True)
   (out/'attacks.json').write_text(json.dumps(rows,indent=2));(out/'filters.json').write_text(json.dumps(sweeps,indent=2))
for filename,data in [('attacks.csv',rows),('filters.csv',[{k:v for k,v in s.items()if k!='filter_log'}for s in sweeps])]:
 with (out/filename).open('w',newline='')as f:
  w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
print('FULL BENCHMARK COMPLETE',flush=True)
