"""Evaluate the shipped raw images; outputs and evidence use portable paths."""
import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent
sys.path.insert(0, str(ROOT / 'defense'))
from operations.AutoDefense import AutoDefense
from operations.PGDDefense import PGDDefense
from operations.DefenseImageUtils import DefenseImageUtils as U
from evaluation import evaluate_pgd, compare_reference


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'generated/evaluation')
    parser.add_argument('--save-submission', action='store_true', help='Refresh the two repaired samples and committed evidence')
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('defense_app', ROOT / 'defense/app.py')
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    model = app.scorer()
    import torch
    import ultralytics
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for example in json.loads((ROOT / 'examples.json').read_text()):
        names = example['images']
        clean = U.loadImage(REPO / 'images' / names['original'])
        attacked = U.loadImage(REPO / 'images' / names['attacked'])
        original_defense, assessment = AutoDefense.select(clean)
        assert assessment['attack_tag'] == 'Unverified'
        assert np.array_equal(clean, original_defense.apply(clean))
        selected, decision = AutoDefense.select(attacked)
        assert decision['attack_tag'] == 'TargetedPGDAttack'
        repaired = selected.apply(attacked)
        clean_after = PGDDefense().apply(clean)
        before = model.predict(attacked)[1]
        after = model.predict(repaired)[1]
        reference = model.predict(clean)[1]
        clean_after_detections = model.predict(clean_after)[1]
        metrics = evaluate_pgd(example['recorded_attack'], before, after)
        delta = int(np.abs(clean.astype(np.int16) - attacked.astype(np.int16)).max())
        assert delta <= example['recorded_attack']['epsilon']
        repaired_path = (REPO / 'images' if args.save_submission else args.output_dir) / names['repaired']
        Image.fromarray(repaired).save(repaired_path)
        # Check reported filename confidence against measured matched confidence.
        expected_name = f"{example['original_object']}_{example['target_object']}_{example['original_object']}_{metrics['source_after']:.2f}_gaussian2_jpeg75.png"
        if expected_name != names['repaired']:
            raise AssertionError(f'Repair filename does not match current model results: {expected_name}')
        rows.append(dict(original_object=example['original_object'], target_object=example['target_object'],
                         images=names, source_detection=example['recorded_attack']['source_detection'],
                         original_confidence=example['recorded_attack']['source_detection']['confidence'],
                         attack_gradient_steps=example['recorded_attack']['gradient_steps'],
                         epsilon=32, step_size=2, iteration_budget=40, seed=42, max_pixel_change=delta,
                         pgd=metrics, reference=compare_reference(reference, before, after, clean_after_detections),
                         detections_original=reference, detections_attacked=before, detections_repaired=after,
                         clean_preserved=True,
                         sha256={key: hashlib.sha256((REPO / 'images' / value).read_bytes()).hexdigest()
                                 for key, value in names.items() if (REPO / 'images' / value).exists()}))
    synthetic_checks = []
    for name, rgb in [('green', np.full((64, 64, 3), [0, 255, 0], dtype=np.uint8)),
                      ('random_texture', np.random.default_rng(42).integers(0, 256, (64, 64, 3), dtype=np.uint8))]:
        defense, decision = AutoDefense.select(rgb)
        assert decision['attack_tag'] == 'Unverified'
        assert type(defense).__name__ == 'PGDDefense'
        synthetic_checks.append(name)
    data = dict(model='yolov8n', model_sha256=hashlib.sha256(app.WEIGHTS.read_bytes()).hexdigest(),
                environment=dict(python=platform.python_version(), torch=torch.__version__, ultralytics=ultralytics.__version__, device='cpu'),
                prediction=dict(confidence_threshold=.01, image_size=640, match_iou=.5),
                score_definition='Post-NMS confidence matched to the original source box; not accuracy or mAP.',
                clean_examples_preserved=len(rows), synthetic_checks=synthetic_checks, examples=rows)
    destination = ROOT / 'evaluation' if args.save_submission else args.output_dir
    destination.mkdir(exist_ok=True, parents=True)
    (destination / 'results.json').write_text(json.dumps(data, indent=2))
    print(json.dumps({r['original_object']: r['pgd'] for r in rows}, indent=2))
    print('Clean preservation and pixel bounds passed.')


if __name__ == '__main__':
    main()
