"""Run actual repair independently of attack assessment and evaluate matched objects."""
import json
from io import BytesIO
import numpy as np
from PIL import Image, ImageOps
from operations.AutoDefense import AutoDefense
from operations.DefenseImageUtils import DefenseImageUtils
from evaluation import compare_reference, evaluate_pgd

def defend(rgb,values,folder,run,scorer,result_html):
    match=AutoDefense.lookup(rgb)
    input_note=''
    if match and match['kind']=='attack_overlay':
        rgb=match['rgb']
        input_note='The uploaded detector visualization was matched to its recorded raw attack. Repair used the raw pixels, excluding boxes and labels.'
    clean=None
    reference_origin=None
    if values.get('clean'):
        with Image.open(BytesIO(values['clean'])) as image:
            clean=np.array(ImageOps.exif_transpose(image).convert('RGB'))
        reference_origin='user_supplied_reference'
    elif match and match['kind']!='original':
        clean=AutoDefense.load_rgb(match['source_path'])
        reference_origin='recorded_attack_input'
    if clean is not None and clean.shape!=rgb.shape:
        raise ValueError('Original reference and input must have identical dimensions.')
    defense,decision=AutoDefense.select(rgb,clean=clean,mode=values.get('defense_mode','auto'))
    defended=defense.apply(rgb)
    Image.fromarray(rgb).save(folder/'source.png')
    DefenseImageUtils.saveResults(rgb,defended,folder/'defended.png',folder/'difference.png')
    # Evaluate exactly the saved pixels, never the displayed overlays.
    defended=DefenseImageUtils.loadImage(folder/'defended.png')
    model=scorer()
    before,det_before,overlay_before=model.predict(rgb)
    after,det_after,overlay_after=model.predict(defended)
    overlay_before.save(filename=str(folder/'input_detected.png'))
    overlay_after.save(filename=str(folder/'defended_detected.png'))
    delta=np.abs(rgb.astype(np.int16)-defended.astype(np.int16))
    processing=dict(applied=type(defense).__name__!='IdentityDefense',pixels_changed=bool(np.any(delta)),
                    changed_channel_fraction=float(np.mean(delta>0)),max_rgb_change=int(delta.max()),
                    mean_absolute_rgb_change=float(delta.mean()))
    report=dict(defense=decision,input_note=input_note,processing=processing,
                yolo_scores=dict(before=before,after=after,confidence_threshold=.01,metric='maximum post-NMS detection confidence; not a recovery metric'),
                detections_before=det_before,detections_after=det_after,
                note='Repair may fail. Model confidence is not accuracy. A higher unrelated-class score does not mean recovery.')
    if clean is not None:
        clean_detections=model.predict(clean)[1]
        clean_after=model.predict(defense.apply(clean))[1]
        reference=compare_reference(clean_detections,det_before,det_after,clean_after)
        reference['origin']=reference_origin
        reference['pixels_differ_from_reference']=bool(np.any(clean!=rgb))
        report['reference_evaluation']=reference
    known=decision.get('known_attack_report')
    if known and known.get('attack')=='TargetedPGDAttack' and 'source_detection'in known:
        report['pgd_evaluation']=evaluate_pgd(known,det_before,det_after)
    (folder/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    return result_html('defense',run,[('source.png','Raw input image'),('defended.png','Repaired image'),
        ('difference.png','Amplified pixel changes'),('defended_detected.png','YOLO after repair (visualization only)')],
        'Image assessment' if not processing['applied'] else 'Image repair: '+type(defense).__name__,report)
