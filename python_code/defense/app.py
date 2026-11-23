
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from html import escape
from io import BytesIO
from email.parser import BytesParser
from email.policy import default

import importlib.util
import json
import os
import sys
import traceback
import uuid
from functools import lru_cache

from pathlib import Path
from urllib.parse import unquote, urlparse, parse_qs

from PIL import Image, ImageOps
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np

from operations.AutoDefense import AutoDefense
from operations.DefenseImageUtils import DefenseImageUtils


# =====================================
# PROJECT PATHS
# =====================================

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent

ATTACKS = PROJECT / "imagepoisoningpy"
WEIGHTS = Path(os.environ.get("YOLO_WEIGHTS", str(PROJECT / "models" / "yolov8n.pt")))

RESULTS = ROOT / "results"

CSS = (
    ROOT / "static" / "style.css"
).read_text(encoding="utf8")

MAX = 12 * 1024 * 1024


# =====================================
# HTML PAGE
# =====================================

def page(which, error=""):

    nav = (
        '<a href="/lab">Collection</a>　<a href="/lab/search">Retrieve</a>　<a href="/attack">Attack</a>　'
        '<a href="/defense">Defense</a>'
    )

    if which == "attack":

        form = '''
        <h1>Attack an <em>image</em></h1>

        <p>
        Upload an original image, select an attack,
        and generate the attacked image.
        </p>

        <form action="/attack/run"
              method="post"
              enctype="multipart/form-data">

            <label>Original image</label>
            <input name="image"
                   type="file"
                   accept="image/*"
                   required>

            <label>Attack method</label>

            <select name="attack">
                <option value="AdversarialPatch">
                    Adversarial Patch
                </option>

                <option value="MomentumAttack">
                    Momentum Attack
                </option>

                <option value="SPSAAttack">
                    SPSA Attack
                </option>

                <option value="NESAttack">
                    NES Attack
                </option>

                <option value="TargetedPGDAttack">
                    Targeted PGD
                </option>
            </select>

            <label>Epsilon</label>
            <input name="epsilon"
                   type="number"
                   value="32"
                   min="1"
                   max="64">

            <label>Iterations</label>
            <input name="iterations"
                   type="number"
                   value="40"
                   min="1"
                   max="100">


<section id="pgd-settings" hidden>
    <h2>Targeted PGD settings</h2>
    <p>Relabel the strongest detected non-target object as your chosen class.
    Success requires a target detection overlapping that original object (IoU ≥ 0.5).</p>
    <label for="target-class">Target class</label>
    <select id="target-class" name="target_class">TARGET_OPTIONS</select>
    <label for="step-size">PGD step size (RGB levels per iteration)</label>
    <input id="step-size" name="step_size" type="number" min="0.1" max="64" step="0.1" value="2">
    <label for="target-confidence">Required target confidence</label>
    <input id="target-confidence" name="target_confidence" type="number" min="0.01" max="1" step="0.01" value="0.5">
    <small>Epsilon limits each RGB channel's change from the original image.
    PGD changes pixels using gradients; reaching the target is not guaranteed.</small>
</section>
<script>
const attackChoice = document.querySelector('select[name="attack"]');
function showPGD() {
  const active = attackChoice.value === 'TargetedPGDAttack';
  document.getElementById('pgd-settings').hidden = !active;
  document.querySelectorAll('#pgd-settings input, #pgd-settings select').forEach(el => el.disabled = !active);
}
attackChoice.addEventListener('change', showPGD);
showPGD();
</script>


            <button type="submit">
                Generate attacked image
            </button>

        </form>

        <section>
            <h2>Available attacks</h2>

            <p>
            Adversarial Patch places the project checkerboard.
            Momentum uses YOLO gradients.
            SPSA and NES use YOLO score queries.
            Targeted PGD uses projected gradient steps to encourage a chosen class at an existing object.
            </p>
        </section>
        '''

        from ultralytics.utils import YAML
        from ultralytics.utils import ROOT as ULTRALYTICS_ROOT
        names = YAML.load(ULTRALYTICS_ROOT / 'cfg/datasets/coco.yaml')['names']
        options = ''.join(f'<option value="{i}">{i}: {escape(name)}</option>' for i, name in names.items())
        form = form.replace('TARGET_OPTIONS', options)

    else:

        form = '''
        <h1>Defend an <em>image</em></h1>

        <p>
        Upload an image to examine its pixels,
        assess available evidence and choose a defense,
        and generate the result.
        </p>

        <form action="/defense/run"
              method="post"
              enctype="multipart/form-data">

            <input name="image"
                   type="file"
                   accept="image/*"
                   required>

            <label for="defense-mode">Defense mode</label>
            <select id="defense-mode" name="defense_mode">
              <option value="auto">Automatic repair (keep recorded originals unchanged)</option>
              <option value="pgd">PGD / pixel-noise repair (Gaussian + JPEG)</option>
              <option value="grid">SPSA / NES grid repair</option>
              <option value="assess">Assess only - do not change pixels</option>
            </select>
            <label for="clean-reference">Optional original image for comparison</label>
            <input id="clean-reference" name="clean" type="file" accept="image/*">
            <p>Upload the raw attacked PNG, without YOLO boxes or labels. You can also use
            "Defend this attack" on an attack result. Unknown attack status does not prevent repair.
            Recorded originals stay unchanged in Automatic mode.</p>
            <button>Examine and defend</button>

        </form>

        <section>
            <h2>What the existing defense does</h2>

            <p>
            Assessment checks for an exact pixel match to a recorded local attack output.
            Texture, colors, filenames and YOLO confidence do not prove an attack.
            PGD repair smooths pixel noise; SPSA/NES repair removes grid offsets.
            Unknown inputs receive noise repair without being labeled as attacked.
            This mitigation may reduce perturbations but cannot guarantee recovery.
            </p>
        </section>
        '''

    error_html = (
        '<p class="error">' + escape(error) + '</p>'
        if error else ''
    )

    return f'''
    <!doctype html>
    <html>
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width">

        <title>Image Defense Lab</title>

        <link rel="stylesheet" href="/style.css">
    </head>

    <body>
        <main>

            <header>
                <b>IMAGE DEFENSE LAB</b>
                <nav>{nav}</nav>
            </header>

            {form}

            {error_html}

            <footer>
                Uses your existing image poisoning
                and image defense classes.
            </footer>

        </main>
    </body>
    </html>
    '''


# =====================================
# RESULT PAGE
# =====================================

def result_html(kind, run, files, info, report):

    imgs = ""

    for name, label in files:

        imgs += f'''
        <figure>
            <img src="/out/{run}/{name}">

            <figcaption>{escape(label)}</figcaption>

            <a download="{name}"
               href="/out/{run}/{name}">
               Download
            </a>
        </figure>
        '''

    scorebox = ""

    if "yolo_scores" in report:

        ys = report["yolo_scores"]

        scorebox = f"""
        <section class='scores'>

            <h2>YOLO maximum detection confidence</h2>

            <p>
            Before defense:
            <strong>{ys['before']:.4f}</strong>
            </p>

            <p>
            After defense:
            <strong>{ys['after']:.4f}</strong>
            </p>

            <small>
            Model confidence is not accuracy.
            </small>

        </section>
        """

    if "defense" in report:
        decision = report["defense"]
        scorebox += f"""<section class="scores"><h2>{escape(decision['assessment'])}</h2>
        <p>{escape(decision['certainty'])}</p><p>{escape(decision['reason'])}</p></section>"""
    if "pgd_evaluation" in report:
        ev = report["pgd_evaluation"]
        status = "Attack target below threshold" if ev['target_below_threshold'] else "Attack target still meets threshold"
        scorebox += f"""<section class="scores"><h2>{status}</h2>
        <p>Target {escape(ev['target_class_name'])}: {ev['target_before']:.4f} → {ev['target_after']:.4f}</p>
        <p>Original class {escape(ev['source_class_name'])}: {ev['source_before']:.4f} → {ev['source_after']:.4f}</p>
        <p>Original-class recovery at confidence ≥ {ev['threshold']:.2f}: {ev['source_recovered_at_threshold']}</p>
        <small>All matches require IoU ≥ 0.5 at the original object. Confidence is not accuracy.</small></section>"""

    if "targeted_success" in report:
        status = "Target reached" if report["targeted_success"] else "Target not reached"
        scorebox += f"""<section class="scores"><h2>{status}</h2>
        <p>Target: {escape(report['target_class_name'])} · Source: {escape(report['source_detection']['name'])}</p>
        <p>Target confidence at the original object: {report['target_confidence_before']:.4f}
        → {report['target_confidence_after']:.4f} (required {report['required_target_confidence']:.2f})</p>
        <p>Maximum RGB change: {report['max_pixel_change']} / {report['epsilon']} allowed;
        gradient steps: {report['gradient_steps']}.</p></section>"""

    action = ""
    if kind == "attack":
        action = f'''<section><h2>Repair this result</h2>
        <p>Use the raw attacked image directly; no download or re-upload is needed.</p>
        <form action="/defense/run" method="post" enctype="multipart/form-data">
        <input type="hidden" name="attack_run" value="{run}">
        <button type="submit">Defend this attack</button></form></section>'''
    if "processing" in report:
        processing = report["processing"]
        label = "Repair applied" if processing['applied'] else "No repair applied"
        scorebox += f"""<section class="scores"><h2>{label}</h2>
        <p>Pixels changed: {processing['pixels_changed']}; maximum RGB change: {processing['max_rgb_change']};
        changed channels: {processing['changed_channel_fraction']:.1%}.</p>
        <p>{escape(report.get('input_note',''))}</p></section>"""
    if "reference_evaluation" in report:
        rows = report["reference_evaluation"]["matched_objects"]
        text = ''.join(f"<tr><td>{escape(row['class_name'])}</td><td>{row['reference_confidence']:.4f}</td><td>{row['before']:.4f}</td><td>{row['after']:.4f}</td></tr>" for row in rows)
        recovered = sum(row['after'] >= .5 for row in rows)
        scorebox += f"""<section class="scores"><h2>Recovery against the original detections</h2>
        <table><thead><tr><th>Original class</th><th>Original</th><th>Attacked</th><th>Repaired</th></tr></thead><tbody>{text}</tbody></table>
        <p>{recovered} / {len(rows)} reference detections matched after repair at confidence ≥ 0.50 and IoU ≥ 0.50.</p>
        <small>The original model predictions are a reference, not human ground truth. Zero recovery is a failed repair.</small></section>"""

    return f'''
    <!doctype html>
    <html>

    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width">

        <title>Result</title>

        <link rel="stylesheet" href="/style.css">
    </head>

    <body>
        <main>

            <header>
                <b>IMAGE DEFENSE LAB</b>

                <nav>
                    <a href="/attack">Attack</a>
                    <a href="/defense">Defense</a>
                </nav>
            </header>

            <h1>{escape(info)}</h1>

            {scorebox}

            {action}

            <div class="grid">
                {imgs}
            </div>

            <a download="report.json" href="/out/{run}/report.json">Download JSON report</a>
            <details>
                <summary>Details</summary>

                <pre>
{escape(json.dumps(report, indent=2))}
                </pre>
            </details>

            <a href="/{kind}">← Back</a>

        </main>
    </body>
    </html>
    '''


# =====================================
# LOAD ATTACK CLASSES
# =====================================

def load_attacks():

    ops = ATTACKS / "operations"

    pkg = "existing_attack_ops"

    if pkg not in sys.modules:

        sp = importlib.util.spec_from_file_location(
            pkg,
            ops / "__init__.py",
            submodule_search_locations=[str(ops)]
        )

        m = importlib.util.module_from_spec(sp)

        sys.modules[pkg] = m

        sp.loader.exec_module(m)

    out = {}

    attack_files = [

        (
            "AdversarialPatch",
            "AdversarialPatchAttack.py",
            "AdversarialPatchAttack"
        ),

        (
            "MomentumAttack",
            "MomentumAttack.py",
            "MomentumAttack"
        ),

        (
            "SPSAAttack",
            "SPSAAttack.py",
            "SPSAAttack"
        ),

        (
            "NESAttack",
            "NESAttack.py",
            "NESAttack"
        ),

        (
            "TargetedPGDAttack",
            "TargetedPGDAttack.py",
            "TargetedPGDAttack"
        )

    ]

    for key, file, cls in attack_files:

        name = pkg + "." + file[:-3]

        if name not in sys.modules:

            sp = importlib.util.spec_from_file_location(
                name,
                ops / file
            )

            m = importlib.util.module_from_spec(sp)

            sys.modules[name] = m

            sp.loader.exec_module(m)

        out[key] = getattr(
            sys.modules[name],
            cls
        )

    return out


# =====================================
# YOLO SCORER
# =====================================

@lru_cache(maxsize=1)
def scorer():

    if not WEIGHTS.is_file():

        raise FileNotFoundError(
            "YOLO weights missing: " + str(WEIGHTS)
        )

    config = ATTACKS / ".ultralytics"

    config.mkdir(exist_ok=True)

    os.environ["YOLO_CONFIG_DIR"] = str(config)

    import torch

    torch.set_num_threads(
        min(4, torch.get_num_threads())
    )

    from ultralytics import YOLO

    sp = importlib.util.spec_from_file_location(
        "existing_yolo_scorer",
        ATTACKS / "YoloScorer.py"
    )

    m = importlib.util.module_from_spec(sp)

    sys.modules[sp.name] = m

    sp.loader.exec_module(m)

    return m.YoloScorer(
        YOLO(str(WEIGHTS)),
        0.01,
        640,
        None,
        "cpu"
    )


# =====================================
# PROCESS IMAGE
# =====================================

def handle(which, values):

    data = values.get("image")
    if which == "defense" and values.get("attack_run"):
        attack_run = values["attack_run"]
        if len(attack_run) != 32 or any(c not in "0123456789abcdef" for c in attack_run):
            raise ValueError("Invalid attack run.")
        raw_path = RESULTS / attack_run / "attacked.png"
        if not raw_path.is_file():
            raise ValueError("Recorded attack image is missing.")
        data = raw_path.read_bytes()

    if not data:

        raise ValueError(
            "Choose an image first."
        )

    with Image.open(BytesIO(data)) as im:

        rgb = np.array(
            ImageOps.exif_transpose(im).convert("RGB")
        )

    run = uuid.uuid4().hex

    folder = RESULTS / run

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

    source = folder / "source.png"

    Image.fromarray(rgb).save(source)

    # =================================
    # DEFENSE
    # =================================

    if which == "defense":
        from defense_service import defend
        return defend(rgb, values, folder, run, scorer, result_html)

    # =================================
    # ATTACK SETTINGS
    # =================================

    attack = values.get(
        "attack",
        "AdversarialPatch"
    )

    epsilon = int(
        values.get("epsilon", "32")
    )

    iterations = int(
        values.get("iterations", "40")
    )

    allowed = {

        "AdversarialPatch",
        "MomentumAttack",
        "SPSAAttack",
        "NESAttack",
        "TargetedPGDAttack"

    }

    if attack not in allowed:

        raise ValueError("Unknown attack.")

    if not 1 <= epsilon <= 64:

        raise ValueError(
            "Epsilon must be between 1 and 64."
        )

    if not 1 <= iterations <= 100:

        raise ValueError(
            "Iterations must be between 1 and 100."
        )

    # =================================
    # LOAD ATTACK AND YOLO
    # =================================

    classes = load_attacks()

    score = scorer()

    cls = classes[attack]

    from existing_attack_ops.MomentumAttack import MomentumAttack

    # =================================
    # CREATE SELECTED ATTACK
    # =================================

    if attack == "TargetedPGDAttack":
        instance = cls(
            epsilon, iterations, score, seed=42,
            target_class=int(values.get("target_class", "0")),
            step_size=float(values.get("step_size", "2")),
            target_confidence=float(values.get("target_confidence", "0.5"))
        )

    elif attack == "AdversarialPatch":

        instance = cls(
            epsilon,
            iterations
        )

    else:

        instance = cls(
            epsilon,
            iterations,
            score,
            seed=42
        )

        if isinstance(instance, MomentumAttack):

            instance.target = 0.55

    # =================================
    # RUN ATTACK
    # =================================

    out = folder / "attacked.png"

    diff = folder / "difference.png"

    _, queries = instance.poisonImage(
        str(source),
        str(out),
        str(diff)
    )

    # =================================
    # YOLO DETECTION
    # =================================

    conf, dets, overlay = score.predict(
        DefenseImageUtils.loadImage(out)
    )

    overlay.save(
        filename=str(folder / "detected.png")
    )

    # =================================
    # REPORT
    # =================================

    report = {

        "attack": attack,

        "epsilon": epsilon,

        "iterations": iterations,

        "max_yolo_confidence": conf,

        "detections": dets,

        "queries": queries,

        "note": "Confidence is not accuracy."

    }

    report.update(getattr(instance, "report", {}))

    (folder / "report.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf8"
    )

    # =================================
    # DISPLAY RESULTS
    # =================================

    return result_html(

        which,
        run,

        [
            ("source.png", "Original image"),
            ("attacked.png", "Raw attacked image - use this for defense"),
            ("difference.png", "Amplified change map"),
            ("detected.png", "YOLO visualization - boxes are not attack pixels")
        ],

        attack,
        report
    )


# =====================================
# HTTP SERVER
# =====================================

class H(BaseHTTPRequestHandler):

    def send(self, code, data, typ):

        self.send_response(code)

        self.send_header(
            "Content-Type",
            typ
        )

        self.send_header(
            "Content-Length",
            str(len(data))
        )

        self.end_headers()

        self.wfile.write(data)

    # =================================
    # GET
    # =================================

    def do_GET(self):

        if self.path == "/":
            self.send_response(302); self.send_header("Location", "/lab"); self.end_headers(); return
        if self.path.startswith("/lab"):
            from lab import web
            try:
                parts = urlparse(self.path).path.strip('/').split('/')
                if len(parts) == 3 and parts[:2] == ['lab', 'image']:
                    record = web.store().get(parts[2])
                    return self.send(200, (web.store().files / record['path']).read_bytes(), 'image/png')
                if len(parts) == 4 and parts[:2] == ['lab', 'artifact']:
                    record = web.store().get(parts[2])
                    if parts[3] not in {'sobel.png','laplacian.png','opened.png','closed.png'}:
                        raise ValueError('Unknown intermediate image.')
                    return self.send(200,(web.store().files/record['id']/parts[3]).read_bytes(),'image/png')
                html = web.get(self.path, sys.modules[__name__])
                if html is None: raise ValueError('Collection page not found.')
                return self.send(200,html.encode(),'text/html; charset=utf-8')
            except (ValueError, OSError) as error:
                return self.send(400,web.layout('Unable to complete action','<p>'+escape(str(error))+'</p>').encode(),'text/html; charset=utf-8')

        p = unquote(
            urlparse(self.path).path
        )

        if p in ("/", "/attack"):

            return self.send(
                200,
                page("attack").encode(),
                "text/html; charset=utf-8"
            )

        if p == "/defense":

            return self.send(
                200,
                page("defense").encode(),
                "text/html; charset=utf-8"
            )

        if p == "/style.css":

            return self.send(
                200,
                CSS.encode(),
                "text/css; charset=utf-8"
            )

        a = p.strip("/").split("/")

        if (
            len(a) == 3
            and a[0] == "out"
            and a[1].isalnum()
            and Path(a[2]).name == a[2]
        ):

            f = RESULTS / a[1] / a[2]

            if f.is_file():

                return self.send(
                    200,
                    f.read_bytes(),
                    "application/json" if f.suffix == ".json" else "image/png"
                )

        self.send(
            404,
            b"Not found",
            "text/plain"
        )

    # =================================
    # POST
    # =================================

    def do_POST(self):

        path = urlparse(
            self.path
        ).path

        which = (
            "attack"
            if path == "/attack/run"
            else "defense"
            if path == "/defense/run"
            else None
        )

        if path.startswith("/lab/"):
            which = "lab"

        if not which:

            return self.send(
                404,
                b"Not found",
                "text/plain"
            )

        try:

            n = int(
                self.headers.get(
                    "Content-Length",
                    "0"
                )
            )

            if n < 0 or (n == 0 and which != 'lab') or n > MAX + 1024 * 1024:

                raise ValueError(
                    "Upload exceeds the 12 MB limit."
                )

            content_type = self.headers.get(
                "Content-Type",
                ""
            )

            body = self.rfile.read(n)
            msg = BytesParser(
                policy=default
            ).parsebytes(

                b"Content-Type: "
                + content_type.encode()
                + b"\r\nMIME-Version: 1.0\r\n\r\n"
                + body

            )

            v = {}
            if content_type.startswith('application/x-www-form-urlencoded'):
                v = {key: values[-1] for key, values in parse_qs(body.decode('utf-8')).items()}

            for part in msg.iter_parts():

                k = part.get_param(
                    "name",
                    header="content-disposition"
                )

                if k in {
                    "id", "label", "trusted", "reference_id", "method", "pipeline",
                    "image",
                    "attack",
                    "epsilon",
                    "iterations",
                    "attack_run",
                    "clean",
                    "defense_mode",
                    "target_class",
                    "step_size",
                    "target_confidence"
                }:

                    v[k] = (
                        part.get_payload(decode=True)
                        if k in {"image", "clean"}
                        else part.get_content().strip()
                    )

            if which == "lab":
                from lab import web
                result = web.post(path, v, sys.modules[__name__])
            else:
                result = handle(which, v)

            self.send(
                200,
                result.encode(),
                "text/html; charset=utf-8"
            )

        except Exception as e:

            traceback.print_exc()

            if which == "lab":
                from lab import web
                return self.send(400,web.layout("Unable to complete action","<p>"+escape(str(e))+"</p>").encode(),"text/html; charset=utf-8")

            self.send(
                400,
                page(
                    which,
                    "Could not process: " + str(e)
                ).encode(),
                "text/html; charset=utf-8"
            )

    # =================================
    # DISABLE LOGGING
    # =================================

    def log_message(self, *args):

        pass


# =====================================
# START SERVER
# =====================================

if __name__ == "__main__":

    RESULTS.mkdir(exist_ok=True)

    print(
        "Open http://127.0.0.1:5000/attack"
    )

    ThreadingHTTPServer(
        ("127.0.0.1", 5000),
        H
    ).serve_forever()
