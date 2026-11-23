"""Repeat the two targeted PGD runs without overwriting the submitted images."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output-dir', type=Path, default=ROOT / 'generated/attacks')
    args = parser.parse_args()
    import sys
    sys.path.insert(0, str(ROOT / 'defense'))
    spec = importlib.util.spec_from_file_location('defense_app', ROOT / 'defense/app.py')
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    model = app.scorer()
    cls = app.load_attacks()['TargetedPGDAttack']
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for example in json.loads((ROOT / 'examples.json').read_text()):
        original = ROOT.parent / 'images' / example['images']['original']
        attack = cls(32, 40, model, seed=42, target_class=example['recorded_attack']['target_class_id'],
                     step_size=2, target_confidence=.5)
        output = args.output_dir / example['images']['attacked']
        attack.poisonImage(original, output, args.output_dir / f"{example['original_object']}_difference.png")
        submitted = np.array(Image.open(ROOT.parent / 'images' / example['images']['attacked']))
        rerun = np.array(Image.open(output))
        report = dict(attack.report, exact_pixel_match_to_submission=bool(np.array_equal(submitted, rerun)))
        (args.output_dir / f"{example['original_object']}_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
