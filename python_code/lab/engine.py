import json,uuid
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from .vision import descriptor,hf_energy,quality,pipeline

class Engine:
    def __init__(self,store,scorer,attack_classes):
        self.store,self.scorer,self.attack_classes=store,scorer,attack_classes
    def ingest(self,rgb,label=None,trusted=False):
        return self.store.add(rgb,self.scorer.predict(rgb)[1],label=label,trusted=trusted)
    def diagnose(self,id):
        record=self.store.get(id);rgb=self.store.rgb(id)
        neighbors=self.store.search(descriptor(rgb),trusted_only=True,exclude=id,limit=3)
        # Retrieval and inference supply independent signals. Provenance is not a decision input.
        nearest=neighbors[0]if neighbors else None
        support={}
        for n in neighbors:
            if n['distance']<=.45:support[n['label']]=support.get(n['label'],0)+(1-n['distance'])**4
        visual=max(support,key=support.get)if support else None
        close=bool(nearest and nearest['distance']<=.45)
        predicted=record['detected_label']if record['confidence']>=.25 else 'uncertain'
        blurred=cv2.GaussianBlur(rgb,(5,5),1)
        bd=self.scorer.predict(blurred)[1]
        best=max(bd,key=lambda d:d['confidence'],default={})
        blur_label=best.get('name','unknown');blur_score=best.get('confidence',0)
        energy=hf_energy(rgb)
        ref_energy=hf_energy(self.store.rgb(nearest['id']))if nearest else None
        inconsistent=bool(close and visual and visual!=predicted)
        flip=bool(inconsistent and blur_label==visual and blur_score>=.25)
        elevated=bool(ref_energy is not None and energy>max(.015,1.8*ref_energy))
        flagged=bool(inconsistent and (flip or elevated))
        result=dict(flagged=flagged,decision='flagged'if flagged else 'no_anomaly'if close and predicted==visual else 'insufficient_evidence',
          visual_label=visual,detector_label=predicted,nearest_distance=nearest['distance']if nearest else None,
          cbir_detector_disagreement=inconsistent,blur_label=blur_label,blur_confidence=blur_score,
          blur_returns_visual_label=flip,high_frequency_energy=energy,reference_high_frequency_energy=ref_energy,
          high_frequency_elevated=elevated,neighbors=[dict(id=n['id'],label=n['label'],distance=n['distance'])for n in neighbors],
          rule='distance <= 0.45 AND CBIR label differs from confident detector label AND (blur returns CBIR label at >=0.25 OR high-frequency energy > max(0.015, 1.8 x nearest reference))',
          caveat='Experimental rule calibrated on a small collection. No-anomaly is not a guarantee of cleanliness.')
        self.store.diagnose(id,result);return result
    def attack(self,id,reference_id,epsilon=8,iterations=40,method='pgd',threshold=.5):
        source=self.store.get(id);reference=self.store.get(reference_id)
        if not reference['trusted']or reference['role']!='original':raise ValueError('Select an indexed trusted original reference.')
        matches=[int(k)for k,v in self.scorer.model.names.items()if v==reference['label']]
        if not matches:raise ValueError('The selected reference label is not a model class.')
        target=matches[0]
        if source['label']==reference['label']:raise ValueError('Choose a reference of a different class.')
        if not 0<epsilon<=64 or not 1<=iterations<=100:raise ValueError('Invalid attack budget.')
        if method not in {'pgd','fgsm'}:raise ValueError('Unknown targeted attack.')
        folder=self.store.root/'experiments'/uuid.uuid4().hex;folder.mkdir(parents=True)
        kwargs=dict(target_class=target,step_size=epsilon if method=='fgsm'else min(1.,epsilon/4),
                    target_confidence=threshold,reference_rgb=self.store.rgb(reference_id),random_start=method!='fgsm')
        attack=self.attack_classes['TargetedPGDAttack'](epsilon,1 if method=='fgsm'else iterations,self.scorer,seed=42,**kwargs)
        rgb,_=attack.poisonImage(self.store.files/source['path'],folder/'attacked.png',folder/'difference.png')
        metrics=quality(self.store.rgb(id),rgb)
        metadata=dict(attack.report,method=method,epsilon=epsilon,iterations=1 if method=='fgsm'else iterations,
                      target_label=reference['label'],reference_id=reference_id,reference_label=reference['label'],metrics=metrics,
                      difference_path=str((folder/'difference.png').relative_to(self.store.root)))
        return self.store.add(rgb,self.scorer.predict(rgb)[1],role='poisoned',parent_id=id,reference_id=reference_id,
                              label=source['label'],attack=metadata,metrics=metrics)
    def restore(self,id,name='jpeg_75'):
        record=self.store.get(id);rgb=self.store.rgb(id)
        result,ops,artifacts=pipeline(rgb,name)
        chain=self.store.lineage(id);original=chain[0]
        reference=self.store.rgb(original['id'])if original['id']!=id else None
        metrics=quality(reference,result)if reference is not None else {}
        found=self.scorer.predict(result)[1]
        if reference is not None:
            from evaluation import matched
            metrics['matched_recovery']=[dict(class_name=d['name'],clean_confidence=d['confidence'],
                before=matched(record['detections'],d['class_id'],d['xyxy']),after=matched(found,d['class_id'],d['xyxy']))for d in original['detections']if d['confidence']>=.25]
        restored=self.store.add(result,found,role='restored',parent_id=id,reference_id=record['reference_id'],
                                label=original['label'],filter_log=ops,metrics=metrics)
        artifact_dir=self.store.files/restored['id'];artifact_dir.mkdir()
        for key,image in artifacts.items():Image.fromarray(image).save(artifact_dir/(key+'.png'))
        return restored
