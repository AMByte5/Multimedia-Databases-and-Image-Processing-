import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .DefenseImageUtils import ImageDefense
from .PGDDefense import PGDDefense
from .GridDefense import GridDefense
from .PatchDefense import PatchDefense

class IdentityDefense(ImageDefense):
    def apply(self, rgb):
        return rgb.copy()

class AutoDefense:
    @staticmethod
    def load_rgb(path):
        with Image.open(path) as image:
            return np.array(ImageOps.exif_transpose(image).convert('RGB'))

    @staticmethod
    def lookup(rgb, results=None):
        """Match recorded raw pixels, original inputs or detector visualizations."""
        results=Path(results) if results else Path(__file__).resolve().parents[1]/'results'
        original_match=None
        for path in sorted(results.glob('*/report.json')):
            try:
                record=json.loads(path.read_text(encoding='utf-8'))
                if 'attack' not in record:
                    continue
                raw_path=path.parent/record.get('attacked_image','attacked.png')
                source_path=path.parent/record.get('source_image','source.png')
                raw=AutoDefense.load_rgb(raw_path)
                source=AutoDefense.load_rgb(source_path)
                if raw.shape==rgb.shape and np.array_equal(raw,rgb) and not np.array_equal(raw,source):
                    return dict(kind='attack',record=record,path=str(path),source_path=str(source_path),rgb=raw)
                if source.shape==rgb.shape and np.array_equal(source,rgb):
                    original_match=dict(kind='original',record=record,path=str(path),source_path=str(source_path),rgb=source)
                overlay_path=path.parent/'detected.png'
                if overlay_path.exists():
                    overlay=AutoDefense.load_rgb(overlay_path)
                    if overlay.shape==rgb.shape and np.array_equal(overlay,rgb):
                        return dict(kind='attack_overlay',record=record,path=str(path),source_path=str(source_path),rgb=raw)
            except (OSError,ValueError,KeyError):
                continue
        return original_match

    @staticmethod
    def known_attack(rgb,results=None):
        match=AutoDefense.lookup(rgb,results)
        return (match['record'],match['path']) if match and match['kind']!='original' else (None,None)

    @staticmethod
    def select(source_or_rgb,rgb=None,clean=None,mode='auto',results=None):
        rgb=np.asarray(source_or_rgb if rgb is None else rgb)
        if mode not in {'auto','pgd','grid','assess'}:
            raise ValueError('Unknown defense mode.')
        match=AutoDefense.lookup(rgb,results)
        report=match['record'] if match and match['kind']!='original' else None
        same_reference=clean is not None and clean.shape==rgb.shape and np.array_equal(clean,rgb)
        if mode=='assess':
            defense=IdentityDefense();reason='Assessment only was explicitly selected; no repair applied.'
        elif mode=='auto' and (same_reference or match and match['kind']=='original'):
            defense=IdentityDefense();reason='Matches the supplied reference or a recorded original input; no repair needed.'
        elif mode=='grid' or mode=='auto' and report and report['attack'] in {'SPSAAttack','NESAttack'}:
            defense=GridDefense();reason='Estimate 32x32 tile offsets from image seams, remove them, then JPEG quality 75.'
        elif mode=='auto' and report and report['attack']=='AdversarialPatch':
            defense=PatchDefense();reason='Inpaint the recorded checkerboard attack regions.'
        else:
            defense=PGDDefense();reason='Apply Gaussian radius 2 and JPEG quality 75. Processing is not evidence of an attack.'
        return defense,dict(
            attack_tag=report['attack'] if report else 'Unverified',
            assessment='Known local attack output' if report else 'Attack status unknown',
            identification_method='exact_local_output_match' if report else 'no_verified_attack_evidence',
            certainty='Exact match to a recorded local output; this is provenance, not a general attack detector.' if report else
                      'No verified attack evidence. Applying a filter does not classify the image as attacked.',
            selected_defense=type(defense).__name__,reason=reason,
            evidence={'local_report':match['path'] if match else None},known_attack_report=report,
            source_path=match['source_path'] if match and report else None,
            matched_kind=match['kind'] if match else None)

    @staticmethod
    def findClean(source,rgb):
        return None
