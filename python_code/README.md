# Python implementation

From the repository root, create an environment and install dependencies:

```powershell
py -3.12 -m venv python_code/.venv
python_code/.venv/Scripts/python.exe -m pip install -r python_code/requirements.txt
```

Place YOLOv8n weights under python_code/models/yolov8n.pt or set YOLO_WEIGHTS.
Run python_code/.venv/Scripts/python.exe python_code/defense/app.py, then open
http://127.0.0.1:5000/lab (collection), /attack or /defense. Windows users may also use the launcher
inside defense/. The weights must be an object-detection model.

Targeted PGD has target class, epsilon, iteration, step-size and confidence controls.
Auto defense uses exact local provenance, not noise heuristics. Two bundled
provenance records point at the raw examples under images/. Unknown uploads receive noise repair without an attack flag. Recorded original
inputs stay unchanged; assess-only is explicit. An optional clean reference
supports matched-object evaluation; its detections are not ground truth.

Evaluation: python_code/.venv/Scripts/python.exe python_code/evaluate_submission.py
Re-run PGD: python_code/.venv/Scripts/python.exe python_code/reproduce_attacks.py
Both write generated outputs to python_code/generated/ by default.

Other attack modules include Momentum, SPSA, NES, Fourier search, and checkerboard.
CLI main.py in imagepoisoningpy/ exposes switches; use a disposable copy of an image
because that older CLI writes result files beside its input. The defense CLI accepts
--defense-mode pgd, --clean ORIGINAL, --weights WEIGHTS and --no-yolo.

To smoke-test the HTTP app, run python_code/test_web.py with the same interpreter.
To rebuild the report/video, install requirements-report.txt and run build_report.py
and make_video.py from python_code/. Both use evaluation/results.json and images/.

## Collection workflow

The /lab pages provide image ingestion, SQLite metadata, visual/text retrieval,
multi-signal diagnosis, target text search and reference selection, reference-guided
targeted FGSM/PGD, classical restoration and parent-linked audit records.

The collection data are created at runtime under python_code/data/ (ignored), or
under LAB_DATA if set. Paths and SQL values are parameterized. Trusted originals
form the retrieval index for diagnosis; uploaded images are not trusted by default.
The schema enables foreign keys and indexes label, status and parent relationships.

Descriptor: 128 HSV joint bins plus 16 gradient-orientation bins, combined with
weights 0.8 and 0.2. Hue is collapsed below saturation 48, and orientation uses a
smoothed image. Query-by-image uses Hellinger distance.

Restoration exposes Gaussian sigma/kernel sweeps, median windows, JPEG and a
contour pipeline with Sobel, Laplacian, opening, closing and detail fusion.
PSNR uses RGB MSE; SSIM uses an 11x11 Gaussian window, sigma 1.5, population
covariance and range 255. Original-model detections are references, not ground truth.

Tests: run test_collection.py. Reproduction: run run_benchmark.py. Neither tool
modifies the committed evaluation evidence; outputs are under generated/.
