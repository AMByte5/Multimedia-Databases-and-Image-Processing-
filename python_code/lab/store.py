import hashlib,json,sqlite3,uuid
from pathlib import Path
from datetime import datetime,timezone
import numpy as np
from PIL import Image
from .vision import descriptor,distance

class Store:
    def __init__(self,root):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.files=self.root/'files';self.files.mkdir(exist_ok=True)
        with self.connect() as db:
            db.executescript('''
            CREATE TABLE IF NOT EXISTS images(
              id TEXT PRIMARY KEY,parent_id TEXT REFERENCES images(id),reference_id TEXT REFERENCES images(id),
              role TEXT NOT NULL,status TEXT NOT NULL,label TEXT NOT NULL,detected_label TEXT,confidence REAL,
              trusted INTEGER NOT NULL DEFAULT 0,path TEXT NOT NULL,sha256 TEXT NOT NULL,created_at TEXT NOT NULL,
              descriptor TEXT NOT NULL,attack TEXT NOT NULL,filter_log TEXT NOT NULL,diagnosis TEXT NOT NULL,
              detections TEXT NOT NULL,metrics TEXT NOT NULL);
            CREATE INDEX IF NOT EXISTS image_status ON images(status);
            CREATE INDEX IF NOT EXISTS image_label ON images(label);
            CREATE INDEX IF NOT EXISTS image_parent ON images(parent_id);
            CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, image_id TEXT REFERENCES images(id),
              timestamp TEXT NOT NULL,action TEXT NOT NULL,details TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS configuration(key TEXT PRIMARY KEY,value TEXT NOT NULL);
            ''')
            version='hsv8x4x4-achromatic48-edge16-blur1-v2'
            old=db.execute("SELECT value FROM configuration WHERE key='descriptor_version'").fetchone()
            if old is None or old[0]!=version:
                for row in db.execute('SELECT id,path FROM images').fetchall():
                    rgb=np.array(Image.open(self.files/row['path']).convert('RGB'))
                    db.execute('UPDATE images SET descriptor=? WHERE id=?',(json.dumps(descriptor(rgb)),row['id']))
                db.execute("INSERT OR REPLACE INTO configuration VALUES('descriptor_version',?)",(version,))
    def connect(self):
        db=sqlite3.connect(self.root/'images.sqlite3',timeout=30);db.row_factory=sqlite3.Row
        db.execute('PRAGMA foreign_keys=ON');return db
    def _decode(self,row):
        if row is None:raise ValueError('Image record not found.')
        d=dict(row)
        for key in ['descriptor','attack','filter_log','diagnosis','detections','metrics']:d[key]=json.loads(d[key])
        return d
    def get(self,id):
        with self.connect()as db:return self._decode(db.execute('SELECT * FROM images WHERE id=?',(id,)).fetchone())
    def rgb(self,id):
        return np.array(Image.open(self.files/self.get(id)['path']).convert('RGB'))
    def add(self,rgb,detections,role='original',parent_id=None,reference_id=None,label=None,trusted=False,attack=None,filter_log=None,metrics=None):
        id=uuid.uuid4().hex;sha=hashlib.sha256(rgb.tobytes()).hexdigest();path=id+'.png'
        Image.fromarray(rgb).save(self.files/path)
        best=max(detections,key=lambda d:d['confidence'],default={})
        label=(label or best.get('name','unknown')).strip().lower()
        status={'original':'clean' if trusted else 'unverified','poisoned':'poisoned','restored':'restored'}[role]
        now=datetime.now(timezone.utc).isoformat()
        values=(id,parent_id,reference_id,role,status,label,best.get('name','unknown'),best.get('confidence',0),int(trusted),path,sha,now,
                json.dumps(descriptor(rgb)),json.dumps(attack or {}),json.dumps(filter_log or []),'{}',json.dumps(detections),json.dumps(metrics or {}))
        with self.connect()as db:
            db.execute('INSERT INTO images VALUES('+','.join(['?']*18)+')',values)
            db.execute('INSERT INTO events(image_id,timestamp,action,details)VALUES(?,?,?,?)',(id,now,'ingest',json.dumps(dict(role=role,parent_id=parent_id,reference_id=reference_id))))
        return self.get(id)
    def list(self,status=None,label=None):
        sql='SELECT * FROM images WHERE 1=1';args=[]
        if status:sql+=' AND status=?';args.append(status)
        if label:sql+=' AND label LIKE ?';args.append('%'+label.lower()+'%')
        with self.connect()as db:return[self._decode(r)for r in db.execute(sql+' ORDER BY created_at DESC',args)]
    def search(self,vector=None,text=None,limit=6,trusted_only=False,exclude=None):
        rows=self.list(label=text)
        if trusted_only:rows=[r for r in rows if r['trusted'] and r['role']=='original']
        if exclude:rows=[r for r in rows if r['id']!=exclude]
        if vector is not None:
            rows=[dict(r,distance=distance(vector,r['descriptor']))for r in rows];rows.sort(key=lambda r:r['distance'])
        return rows[:limit]
    def diagnose(self,id,result):
        with self.connect()as db:
            role=db.execute('SELECT role FROM images WHERE id=?',(id,)).fetchone()[0]
            status='flagged' if result['flagged'] else ('restored' if role=='restored' else 'poisoned' if role=='poisoned' else 'clean' if result['decision']=='no_anomaly' else 'unverified')
            db.execute('UPDATE images SET diagnosis=?,status=? WHERE id=?',(json.dumps(result),status,id))
            db.execute('INSERT INTO events(image_id,timestamp,action,details)VALUES(?,?,?,?)',(id,datetime.now(timezone.utc).isoformat(),'diagnosis',json.dumps(result)))
    def audit(self,id):
        with self.connect()as db:return[dict(r)for r in db.execute('SELECT * FROM events WHERE image_id=? ORDER BY id',(id,))]
    def lineage(self,id):
        seen=set();chain=[]
        while id:
            if id in seen:raise ValueError('Lineage cycle detected.')
            seen.add(id);r=self.get(id);chain.append(r);id=r['parent_id']
        return list(reversed(chain))
