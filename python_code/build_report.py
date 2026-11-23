"""Build the submission PDF from the raw images and measured JSON evidence."""
from pathlib import Path
import json
from reportlab.pdfgen import canvas
from reportlab.lib import colors
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Paragraph, Table, TableStyle
from reportlab.lib.styles import ParagraphStyle

ROOT = Path(__file__).resolve().parents[1]
W, H = 595.276, 841.89
INK = colors.HexColor('#17342F')
MUTED = colors.HexColor('#566B64')
ACCENT = colors.HexColor('#227A61')
BG = colors.HexColor('#F3F6F1')
data = json.loads((ROOT / 'python_code/evaluation/results.json').read_text())
c = canvas.Canvas(str(ROOT / 'report.pdf'), pagesize=(W, H))
c.setTitle('Targeted PGD and Image Defense | Section 2 Group 09')
c.setAuthor('Section 2 - Group 09')
style = ParagraphStyle('body', fontName='Helvetica', fontSize=10.5, leading=15,
                       textColor=INK, spaceAfter=8)


def para(text, x, y, width=499, size=10.5, color=INK, bold=False):
    st = ParagraphStyle('p', parent=style, fontSize=size, leading=size * 1.43,
                        textColor=color, fontName='Helvetica-Bold' if bold else 'Helvetica')
    p = Paragraph(text, st)
    _, h = p.wrap(width, H)
    p.drawOn(c, x, y - h)
    return y - h


def header(number, label):
    c.setFillColor(BG)
    c.rect(0, 0, W, H, fill=1, stroke=0)
    c.setFillColor(ACCENT)
    c.rect(48, H - 46, 24, 4, fill=1, stroke=0)
    c.setFont('Helvetica-Bold', 9)
    c.drawString(82, H - 46, 'MULTIMEDIA DATABASE | SECTION 2 | GROUP 09')
    c.setStrokeColor(colors.HexColor('#D4DED6'))
    c.line(48, 48, W - 48, 48)
    c.setFillColor(MUTED)
    c.setFont('Helvetica', 8)
    c.drawString(48, 32, label)
    c.drawRightString(W - 48, 32, f'{number} / 4')


def title(label, subtitle=None):
    y = para(label, 48, H - 78, size=27, bold=True)
    if subtitle:
        y = para(subtitle, 48, y - 10, size=11, color=MUTED)
    return y - 26


def section(label, y):
    return para(label, 48, y, size=14, bold=True) - 10


def image(path, x, y, width, height):
    c.setFillColor(colors.white)
    c.roundRect(x, y, width, height, 5, fill=1, stroke=0)
    c.drawImage(ImageReader(str(path)), x + 5, y + 5, width - 10, height - 10,
                preserveAspectRatio=True, anchor='c', mask='auto')


header(1, 'Project overview - prepared 23 November 2026')
y = title('When the label changes,\nthe object does not.'.replace('\n', '<br/>'),
          'Targeted adversarial PGD against YOLOv8n, with preprocessing defense and evidence-based assessment.')
y = section('Purpose and scope', y)
y = para('This project studies inference-time evasion: changing image pixels so a fixed object detector predicts a chosen wrong class. '
         'It does not poison training data or retrain the model. Two user-provided project images are used as worked examples.', 48, y)
y = para('The Python implementation contains genuine gradient-based targeted PGD. The Java code supplies separate checkerboard and random-perturbation baselines. '
         'A local web interface supports attack configuration, defense, downloads and numeric reports.', 48, y - 10)
y = section('Measured outcome', y - 22)
rows = [['Original object', 'Attack target', 'Target after PGD', 'Original after repair'],
        ['Car (0.9468)', 'Person', '0.5588', '0.9555'],
        ['Giraffe (0.8772)', 'Toilet', '0.5074', '0.8313']]
t = Table(rows, colWidths=[130, 100, 128, 141], rowHeights=[30, 32, 32])
t.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), INK), ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
                       ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'), ('FONTSIZE', (0, 0), (-1, -1), 9),
                       ('BACKGROUND', (0, 1), (-1, -1), colors.white), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
                       ('LINEBELOW', (0, 1), (-1, -1), .5, colors.HexColor('#D4DED6'))]))
t.wrapOn(c, 499, 150)
t.drawOn(c, 48, y - 94)
y -= 112
y = para('Scores are post-NMS model confidence at the original object location (IoU >= 0.5), <b>not accuracy or mAP</b>. '
         'Both attack targets fall below 0.50 after defense. Both examples recover their original class above 0.50.', 48, y, size=10)
for i, ex in enumerate(data['examples']):
    image(ROOT / 'images' / ex['images']['original'], 48 + i * 255, 82, 244, 169)
c.showPage()

header(2, 'Methods and implementation')
y = title('Attack, project, evaluate.', 'A fixed model, a chosen target, and a bounded change to image pixels.')
y = section('Targeted PGD in this implementation', y)
y = para('YOLOv8n supports the 80 COCO classes [2, 3]. The user chooses a target. The source is the highest-confidence original detection of a different class. '
         'Locations in the model output that overlap that source object are fixed before optimization. The objective increases the target score while reducing the strongest competing class score at those locations.', 48, y)
y = para('PGD updates image pixels in the sign-gradient direction and projects them back into a permitted region [1]. Here the permitted region is the original RGB image plus/minus epsilon per channel, intersected with valid pixel values [0, 255]. '
         'The model is copied in memory with its parameters frozen; only image pixels change.', 48, y - 10)
y = para('<b>Update:</b> x_next = project(x + alpha * sign(gradient(objective))).<br/>'
         '<b>Projection:</b> clamp to [max(0, original - epsilon), min(255, original + epsilon)].', 60, y - 14, width=475, size=10)
y = section('Fixed test configuration', y - 24)
y = para('YOLOv8n detection; CPU; input size 640; inference threshold 0.01; L-infinity epsilon 32 RGB levels; step size 2; maximum 40 gradient steps; random seed 42; required target confidence 0.50. '
         'Candidates are rounded to uint8 and checked with normal post-NMS inference. Optimization stops when the target criterion is met or the budget is exhausted. The saved PNG is evaluated again.', 48, y)
y = section('Defense: Gaussian smoothing followed by JPEG', y - 24)
y = para('PGDDefense applies Gaussian smoothing at radius 2, then JPEG compression at quality 75. The decompressed result is saved losslessly as PNG. '
         'These operations can reduce pixel perturbations but can also damage useful detail. They are preprocessing mitigations, not certified protection and not reconstruction of the hidden original.', 48, y)
y = section('Java baseline versus targeted Python PGD', y - 24)
y = para('Java AdversarialPatch places fixed magenta/green checkerboards. SquareAttack, SimBAAttack and PGDAttack produce random perturbation baselines without model feedback. '
         'Despite its historical class name, the Java PGDAttack is not a gradient-based targeted attack. TargetedPGDAttack.py is the method evaluated in this report.', 48, y)
c.showPage()

header(3, 'Raw image examples and results')
y = title('Two examples. Six raw files.', 'No bounding boxes or labels are drawn on the submitted images.')
for row, ex in enumerate(data['examples']):
    top = 663 - row * 277
    para(f"{row + 1:02d}  {ex['original_object'].capitalize()} to {ex['target_object']}", 48, top, size=15, bold=True)
    for col, key in enumerate(['original', 'attacked', 'repaired']):
        x = 48 + col * 171
        image(ROOT / 'images' / ex['images'][key], x, top - 199, 157, 167)
        score = ex['original_confidence'] if key == 'original' else ex['pgd']['target_before'] if key == 'attacked' else ex['pgd']['source_after']
        label = ex['original_object'] if key != 'attacked' else ex['target_object']
        para(f"<b>{key.capitalize()}</b> | {label}: {score:.4f}", x, top - 210, 157, size=9)
    pgd = ex['pgd']
    para(f"{ex['attack_gradient_steps']} PGD steps; max RGB change {ex['max_pixel_change']}/32. "
         f"Matched target after repair: {pgd['target_after']:.4f}. "
         f"Original class above 0.50: {'yes' if pgd['source_recovered_at_threshold'] else 'no'}.", 48, top - 237, size=9.5)
para('Filename scores are rounded to two decimals. The attack score is for the target overlapping the original source box; '
     'it can differ from the maximum target confidence elsewhere in the image. Full detections, bounding-box coordinates and hashes are in python_code/evaluation/results.json.',
     48, 91, size=9, color=MUTED)
c.showPage()

header(4, 'Assessment, reproduction and limitations')
y = title('Assess evidence, not texture.', 'Avoid false attack claims on ordinary images.')
y = section('Assessment and verification', y)
y = para('The original noise/color heuristic could confuse natural texture or bright colors with an attack. Automatic mode now requires an exact decoded-pixel match to a recorded local attack output. '
         'This establishes local provenance; it is not a general adversarial detector. Unmatched images are marked <b>Attack status unknown</b> and receive noise repair. Recorded original inputs stay unchanged. Users may select PGD, grid repair or assessment-only. SPSA/NES grid repair estimates tile offsets from pixel seams; it uses no original pixels.', 48, y)
y = para('The packaged evaluator preserves the two recorded original images. Two synthetic cases receive no attack flag; processing and attack assessment are separate. '
         'Earlier project checks also preserved six distinct original source images. Both bundled attack examples reproduce pixel-for-pixel with the tested environment, and all RGB changes remain within epsilon. Java compilation and patch execution pass.', 48, y - 9)
y = para('PGD assessment reports target suppression and original-class recovery separately, using same-location IoU matching. Optional clean-reference uploads also compare detections before defense, after defense and on the reference after the same filter. '
         'Reference detections are not human ground truth. Car confidence rises to 0.9555 and giraffe to 0.8313. The interface reports matched recovery rather than unrelated maximum confidence.', 48, y - 9)
y = section('Reproduce the submission', y - 19)
y = para('Use Java 21 and Python 3.12. Install python_code/requirements.txt, supply YOLOv8n locally under python_code/models/yolov8n.pt or set YOLO_WEIGHTS, then start python_code/defense/app.py. '
         'The attack and defense pages are served at http://127.0.0.1:5000. Full commands are in the READMEs.', 48, y)
y = para('Run python_code/evaluate_submission.py to check the raw samples and python_code/reproduce_attacks.py to rerun PGD. '
         'Tested environment: Python 3.12; PyTorch 2.14.1+cpu; Ultralytics 8.4.173. Model SHA-256 and complete metrics are recorded in evaluation/results.json. '
         'Report/video source scripts are included. The submitted video is an actual screen demonstration, retimed from 47.13 to 45 seconds with its original audio preserved.', 48, y - 8)
y = section('Limits and source material', y - 19)
y = para('Two selected examples cannot establish general attack success, robustness, classification accuracy or mAP. Adaptive attacks may defeat preprocessing. '
         'Lossy changes to a known output break exact provenance matching. The included images are user-provided samples whose original provenance was not documented; no external image dataset or model weights are submitted.', 48, y, size=9.5)
y = para('[1] Madry et al. <i>Towards Deep Learning Models Resistant to Adversarial Attacks.</i> '
         '<link href="https://arxiv.org/abs/1706.06083" color="#227A61">arxiv.org/abs/1706.06083</link><br/>'
         '[2] Ultralytics YOLOv8: <link href="https://docs.ultralytics.com/models/yolov8/" color="#227A61">docs.ultralytics.com/models/yolov8/</link><br/>'
         '[3] COCO classes: <link href="https://docs.ultralytics.com/datasets/detect/coco/" color="#227A61">docs.ultralytics.com/datasets/detect/coco/</link>',
         48, y - 14, size=8.5, color=MUTED)
if y < 55:
    raise RuntimeError('Page 4 overflows; adjust report layout.')
c.save()
print(ROOT / 'report.pdf')
