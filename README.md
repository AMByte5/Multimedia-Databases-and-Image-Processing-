# Multimedia Databases & Image Processing

### Adversarial Image Analysis, Content-Based Retrieval and Image Restoration

**Academic Project — Section 2 | Group 09**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Java](https://img.shields.io/badge/Java-21-ED8B00)
![YOLOv8](https://img.shields.io/badge/Model-YOLOv8n-111827)
![OpenCV](https://img.shields.io/badge/OpenCV-Image_Processing-5C3EE8?logo=opencv)
![SQLite](https://img.shields.io/badge/Database-SQLite-003B57?logo=sqlite)
![Project](https://img.shields.io/badge/Type-Academic_Project-2563EB)

---

## 1. Project Overview

This project integrates multimedia database management, computer vision,
adversarial image processing and content-based image retrieval (CBIR)
into an interactive experimental platform.

The system investigates how controlled image perturbations influence
the predictions of a deep-learning object detector and how classical
image-processing techniques can help restore correct object detection.

Beyond image manipulation, the project provides a structured multimedia
database that supports image ingestion, visual similarity search,
metadata filtering, anomaly diagnosis, restoration and processing-history
inspection.

The objective is to demonstrate the relationship between image content,
visual representations, database retrieval and the reliability of
artificial intelligence models.

## 2. Project Scope

The project focuses on integrating multimedia database management,
computer vision, visual similarity retrieval and image restoration
within a unified experimental platform.

It provides a practical environment for studying image-processing
techniques and evaluating the reliability of object-detection models.

## 3. Project Objectives

- Implement a structured multimedia image database.
- Extract meaningful visual features from image content.
- Support text-based and content-based image retrieval.
- Evaluate object detection using YOLOv8n.
- Investigate the effects of adversarial image perturbations.
- Identify inconsistencies between visual similarity and model predictions.
- Apply classical image-processing techniques for image restoration.
- Evaluate image similarity and object-detection recovery quantitatively.
- Preserve image provenance and processing history.
- Provide a reproducible experimental environment.

## 4. System Architecture

The system consists of interconnected modules responsible for image
processing, object detection, multimedia storage, retrieval and evaluation.

```mermaid
flowchart TD
    A[Input Image] --> B[Image Ingestion]
    B --> C[YOLOv8n Object Detection]
    B --> D[Visual Feature Extraction]

    C --> E[Multimedia Database]
    D --> E

    E --> F[Text and Visual Retrieval]
    E --> G[Controlled Adversarial Experiments]

    G --> H[Modified Image]
    H --> I[Anomaly Diagnosis]
    H --> J[Image Restoration]

    F --> I
    J --> K[Object Detection Re-evaluation]
    K --> L[Quality and Recovery Metrics]

    H --> E
    J --> E
    L --> E
    I --> E
```

The database acts as the central component connecting image records,
visual descriptors, detection results and experimental processing history.

## 5. Core Features

### 5.1 Multimedia Database

The multimedia collection is managed using SQLite, with image files
stored separately on the local filesystem.

Each image record includes:

- Unique image identifier
- Original or reference class label
- Detected object class and confidence
- Image role and processing status
- Visual feature descriptor
- File path and SHA-256 content hash
- Creation timestamp
- Object detection results
- Adversarial experiment metadata
- Restoration operations
- Image quality measurements
- Parent-image and reference-image relationships

The database contains three main tables:

| Table | Purpose |
|---|---|
| `images` | Image records, descriptors, metadata and relationships |
| `events` | Timestamped processing and diagnosis history |
| `configuration` | Internal configuration and descriptor versioning |

Indexes on image labels, processing status and parent identifiers
support metadata queries and relationship traversal.

Foreign-key constraints maintain relationships between related records.

### 5.2 Content-Based Image Retrieval (CBIR)

The system supports image retrieval based on visual content rather
than relying exclusively on filenames or manually assigned labels.

The visual descriptor consists of 144 features:

| Feature | Dimensions | Weight |
|---|---:|---:|
| HSV color histogram | 128 | 80% |
| Gradient orientation histogram | 16 | 20% |
| Total | 144 | 100% |

The HSV histogram describes the color distribution of an image,
while gradient orientations represent structural and edge information.

Visual similarity is calculated using Hellinger distance.

The retrieval module supports:

- Query by image
- Query by text or class label
- Image status filtering
- Similarity-based ranking
- Trusted-reference retrieval
- Selection of target-class reference images

Trusted original images form the reference collection used by the
anomaly diagnosis module.

### 5.3 Object Detection

YOLOv8n is used to identify objects and evaluate the effect of image
processing on model predictions.

The detector produces:

- Object class
- Detection confidence
- Bounding-box coordinates

Object-detection confidence is compared across original,
modified and restored images.

Intersection over Union (IoU) is used to match detections
to the corresponding original object location.

A matching threshold of IoU >= 0.5 is used for the reported
object-level evaluation.

### 5.4 Adversarial Image Processing

The project evaluates controlled adversarial perturbations to study
the sensitivity of object-detection models.

The Python implementation includes:

- Fast Gradient Sign Method (FGSM)
- Projected Gradient Descent (PGD)
- Momentum-based perturbation
- SPSA
- NES
- Fourier-based search
- Checkerboard perturbation

The main quantitative comparison focuses on targeted FGSM and PGD.

The Java component provides additional image perturbation baselines,
including checkerboard, Square-inspired, SimBA-inspired and
PGD-inspired methods.

The Java baselines do not calculate YOLO gradients.
The actual gradient-based targeted PGD implementation is provided
in Python.

### 5.5 Image Anomaly Diagnosis

The system combines visual retrieval and object detection to
identify potentially adversarial image modifications.

The diagnosis module evaluates three complementary signals:

1. Disagreement between the visual retrieval label and the
   object detector's prediction.
2. Changes in object detection after Gaussian smoothing.
3. Elevated high-frequency image energy relative to a trusted reference.

An image is flagged when the visual retrieval evidence indicates
an inconsistency and at least one additional processing signal
supports the anomaly decision.

The diagnosis is based on image content and model behavior,
not on the image filename.

This is an experimental diagnosis method rather than a guaranteed
adversarial-image detector.

### 5.6 Image Restoration

Classical image-processing operations are used to reduce
perturbations and evaluate object-detection recovery.

Implemented restoration techniques include:

| Technique | Purpose |
|---|---|
| Gaussian filtering | Reduce high-frequency image variations |
| Median filtering | Suppress local noise |
| JPEG recompression | Reduce selected perturbations through compression |
| Sobel operator | Extract gradient-based edge information |
| Laplacian operator | Extract second-order intensity variations |
| Morphological opening | Remove small structures from contour masks |
| Morphological closing | Connect and refine contour regions |
| Contour-guided fusion | Reintroduce selected structural details |

The contour-based pipeline combines smoothing, edge extraction,
morphological processing and controlled detail fusion.

Restoration produces a separate image record without replacing
the original input.

### 5.7 Image Lineage and Audit History

The system preserves relationships between original, modified
and restored images.

```mermaid
flowchart LR
    A[Original Image] --> B[Modified Image]
    B --> C[Restored Image]

    A -.-> D[Image Metadata]
    B -.-> E[Experiment Parameters]
    C -.-> F[Restoration Metrics]

    D --> G[Processing History]
    E --> G
    F --> G
```

These relationships support traceability and inspection of the
operations applied to each image.

## 6. Interactive Web Application

The local web application provides a unified interface for
interacting with the multimedia collection and image-processing modules.

| Interface | Function |
|---|---|
| `/lab` | Multimedia collection and image ingestion |
| `/lab/search` | Text and visual image retrieval |
| `/attack` | Controlled image perturbation experiments |
| `/defense` | Image restoration and evaluation |

The application is implemented using Python's built-in HTTP server
with HTML, CSS and Python-based processing modules.

The multimedia collection supports:

- Importing the demonstration collection
- Uploading new images
- Registering verified clean reference images
- Browsing image records
- Searching visually similar images
- Inspecting detection results
- Performing controlled experiments
- Applying restoration pipelines
- Reviewing image quality and processing history

## 7. Experimental Evaluation

The project evaluates detection performance, visual similarity,
image restoration and anomaly diagnosis.

### 7.1 Evaluation Metrics

| Metric | Description |
|---|---|
| YOLO Confidence | Confidence associated with a detected object |
| IoU | Spatial overlap between object bounding boxes |
| MSE | Mean squared pixel-level difference |
| PSNR | Pixel-level image similarity expressed in decibels |
| SSIM | Structural similarity between two images |
| Maximum RGB Change | Maximum absolute pixel-channel modification |
| Precision | Proportion of flagged positive cases that are correct |
| Recall | Proportion of positive cases successfully identified |

Detection confidence must not be interpreted as classification
accuracy or mean Average Precision (mAP).

Original-model predictions serve as experimental references,
not independently annotated ground truth.

### 7.2 Original Image Restoration Examples

The original submission includes two representative image
perturbation and restoration examples.

| Original Object | Original Confidence | Modified Prediction | Modified Confidence | Restored Prediction | Restored Confidence |
|---|---:|---|---:|---|---:|
| Car | 94.68% | Person | 55.88% | Car | 95.55% |
| Giraffe | 87.72% | Toilet | 50.74% | Giraffe | 83.13% |

Both restored examples recovered the original object class
above the selected confidence threshold of 0.50.

The numerical values are recorded in
[`evaluation/results.json`](python_code/evaluation/results.json).

#### Car Restoration Example

| Original | Modified | Restored |
|---|---|---|
| ![Original car](images/car_0.95.png) | ![Modified car](images/car_0.95_to_person_0.56_yolov8n_targetedpgd.png) | ![Restored car](images/car_person_car_0.96_gaussian2_jpeg75.png) |
| Car: 94.68% | Person: 55.88% | Car: 95.55% |

#### Giraffe Restoration Example

| Original | Modified | Restored |
|---|---|---|
| ![Original giraffe](images/giraffe_0.88.png) | ![Modified giraffe](images/giraffe_0.88_to_toilet_0.51_yolov8n_targetedpgd.png) | ![Restored giraffe](images/giraffe_toilet_giraffe_0.83_gaussian2_jpeg75.png) |
| Giraffe: 87.72% | Toilet: 50.74% | Giraffe: 83.13% |

### 7.3 Extended FGSM and PGD Evaluation

The extended evaluation compares FGSM and PGD across two
source-to-target class pairs and three perturbation budgets.

| Method | Tested Configurations | Successful Configurations |
|---|---:|---:|
| FGSM | 6 | 0 |
| PGD | 6 | 6 |
| Total | 12 | 6 |

At the smallest tested perturbation budget of 2/255,
the PGD experiments produced the following results:

| Source | Target | Target Confidence | SSIM | PSNR |
|---|---|---:|---:|---:|
| Car | Person | 58.99% | 0.9888 | 45.22 dB |
| Giraffe | Zebra | 57.40% | 0.9937 | 46.04 dB |

These results demonstrate that high visual similarity does not
necessarily imply stable object-detection predictions.

### 7.4 Restoration Filter Evaluation

The committed evaluation includes 28 restoration trials
across different images, perturbation budgets and filtering methods.

Selected results from the experiments at epsilon 8/255:

| Restoration Method | Car Recovery Confidence | Giraffe Recovery Confidence |
|---|---:|---:|
| Gaussian filtering (sigma 2) | 92.69% | 86.09% |
| Median filtering (5x5) | 79.16% | 82.96% |
| JPEG recompression (quality 75) | 0.00% | 86.63% |
| Contour-based restoration | 92.43% | 85.84% |

The results illustrate that restoration effectiveness depends
on the image and perturbation characteristics.

A single restoration technique is not universally optimal.

### 7.5 Anomaly Diagnosis Results

The experimental diagnosis module was evaluated using eight
successful modified-image cases and seven original references.

| Outcome | Count |
|---|---:|
| True positives | 7 |
| False negatives | 1 |
| True negatives | 7 |
| False positives | 0 |

| Metric | Observed Result |
|---|---:|
| Precision | 100% |
| Recall | 87.5% |

These results are exploratory. The evaluation reuses source
scenes from the reference collection and does not establish
generalization to an independent dataset.

### 7.6 Image Retrieval Results

The visual retrieval module correctly retrieved the expected
class for all seven exact-reference queries.

This is an exact-query sanity check, not a held-out estimate
of retrieval accuracy.

### 7.7 Experimental Evidence

Detailed numerical results are available in the repository:

- [Original evaluation results](python_code/evaluation/results.json)
- [Extended experiment results](python_code/evaluation/full/attacks.csv)
- [Restoration filter results](python_code/evaluation/full/filters.csv)
- [Anomaly diagnosis results](python_code/evaluation/full/diagnosis.json)
- [Visual retrieval results](python_code/evaluation/full/retrieval.json)

## 8. Technologies Used

| Technology | Purpose |
|---|---|
| Python 3.12 | Main processing and application logic |
| Java 21 | Image perturbation baselines |
| YOLOv8n | Deep-learning object detection |
| PyTorch | Model execution and gradient-based experiments |
| OpenCV | Image processing and feature extraction |
| NumPy | Numerical computations |
| Pillow | Image loading and manipulation |
| SQLite | Multimedia metadata and processing history |
| HTML and CSS | Interactive web interface |
| JSON and CSV | Experimental results and reproducibility |

## 9. Repository Structure

```text
.
├── images/
│   └── Original, modified, restored and reference images
│
├── java_code/
│   ├── src/
│   └── README.md
│
├── python_code/
│   ├── defense/
│   │   └── app.py
│   ├── imagepoisoningpy/
│   ├── lab/
│   │   ├── engine.py
│   │   ├── store.py
│   │   ├── vision.py
│   │   └── web.py
│   ├── evaluation/
│   │   ├── results.json
│   │   └── full/
│   ├── models/
│   ├── collection.json
│   ├── examples.json
│   ├── requirements.txt
│   ├── evaluate_submission.py
│   ├── reproduce_attacks.py
│   ├── run_benchmark.py
│   ├── test_collection.py
│   ├── test_web.py
│   └── README.md
│
├── Group09_Presentation.pptx
├── report.pdf
├── 45sec_video.mp4
└── README.md
```

### Main Multimedia Modules

| Module | Responsibility |
|---|---|
| `lab/store.py` | Database operations, metadata, retrieval and lineage |
| `lab/vision.py` | Feature extraction, similarity and restoration |
| `lab/engine.py` | Detection, diagnosis and processing orchestration |
| `lab/web.py` | Multimedia collection web interface |
| `defense/app.py` | Local HTTP application entry point |
| `run_benchmark.py` | Extended experiment reproduction |
| `test_collection.py` | Multimedia collection integration checks |

## 10. Installation and Execution

### Prerequisites

- Python 3.12
- Java Development Kit 21 for the Java component
- YOLOv8n object-detection model weights
- Git

### Step 1 — Clone the Repository

```bash
git clone https://github.com/AMByte5/Multimedia-Databases-and-Image-Processing-.git

cd Multimedia-Databases-and-Image-Processing-
```

### Step 2 — Set Up the Python Environment

The following commands are intended for Windows PowerShell.

```powershell
py -3.12 -m venv python_code/.venv

python_code/.venv/Scripts/python.exe -m pip install -r python_code/requirements.txt
```

### Step 3 — Configure the Model

Obtain the YOLOv8n detection weights from the official
[Ultralytics project](https://docs.ultralytics.com/models/yolov8/).

Place the model at:

```text
python_code/models/yolov8n.pt
```

Alternatively, configure the `YOLO_WEIGHTS` environment
variable to point to the model file.

Model weights and virtual environments are intentionally
excluded from the repository.

### Step 4 — Run the Application

From the repository root:

```powershell
python_code/.venv/Scripts/python.exe python_code/defense/app.py
```

Open the multimedia collection in a browser:

[http://127.0.0.1:5000/lab](http://127.0.0.1:5000/lab)

Select **Ingest demonstration collection** to initialize
the local multimedia database and import the bundled references.

The database and generated image records are created at runtime.

### Step 5 — Run Integration Checks

```powershell
python_code/.venv/Scripts/python.exe python_code/test_web.py

python_code/.venv/Scripts/python.exe python_code/test_collection.py
```

The collection integration script checks image ingestion,
reference search, anomaly diagnosis, contour restoration and retrieval.

### Step 6 — Reproduce the Evaluation

```powershell
python_code/.venv/Scripts/python.exe python_code/evaluate_submission.py

python_code/.venv/Scripts/python.exe python_code/run_benchmark.py
```

The benchmark script reproduces the 12 FGSM/PGD configurations
and the epsilon-8 restoration filter sweep.

Generated experimental outputs are stored under
`python_code/generated/`.

The complete committed evaluation additionally includes
restoration results at epsilon 2/255.

### Java Component

The Java implementation requires Java 21 and does not
depend on external Java libraries.

See the [Java implementation guide](java_code/README.md)
for compilation and execution instructions.

## 11. Project Deliverables

| Deliverable | Description | Link |
|---|---|---|
| Project Report | Methodology, original experiments and evaluation | [PDF Report](report.pdf) |
| Presentation | Project methodology and extended multimedia workflow | [PowerPoint](Group09_Presentation.pptx) |
| Demonstration | 45-second application demonstration | [Video](45sec_video.mp4) |
| Python Implementation | Multimedia database and image-processing system | [Source Code](python_code/) |
| Java Implementation | Image perturbation baselines | [Source Code](java_code/) |
| Image Collection | Original, modified, restored and reference samples | [Images](images/) |
| Experimental Evidence | Detailed quantitative evaluation | [Results](python_code/evaluation/) |

**Deliverable note:** The presentation and extended evaluation
files describe the updated multimedia database and CBIR workflow.
The committed PDF report and demonstration video correspond to
the earlier implementation. Their extended-workflow revisions
remain pending.

## 12. Limitations

- Experiments are conducted on a limited collection of selected images.
- The complete image dataset is not included.
- Object-detection confidence is not equivalent to model accuracy.
- Original-model detections are experimental references,
  not independently established ground truth.
- Exact-reference retrieval does not establish performance on unseen images.
- Anomaly diagnosis has not been validated on an independent dataset.
- Restoration effectiveness varies according to image content
  and perturbation characteristics.
- Local execution requires compatible dependencies and model weights.
- Image sources and reuse permissions must be confirmed
  before redistribution.

## 13. Conclusion

This project demonstrates an integrated approach to multimedia
database management, image retrieval, adversarial image analysis
and classical image restoration.

The multimedia database provides structured storage and traceability,
while content-based retrieval provides an independent representation
of visual image content.

The experimental results illustrate how image modifications can
affect object-detection predictions while preserving substantial
visual similarity, and how appropriate restoration techniques
can recover the original object prediction in selected cases.

By combining database technologies, computer vision, image processing
and quantitative evaluation, this project provides a comprehensive
academic platform for understanding multimedia information management
and evaluating the reliability of artificial intelligence models.

## 14. References

1. Madry et al., *Towards Deep Learning Models Resistant to
   Adversarial Attacks*.
   https://arxiv.org/abs/1706.06083

2. Ultralytics, *YOLOv8 Documentation*.
   https://docs.ultralytics.com/models/yolov8/

3. Ultralytics, *COCO Dataset Documentation*.
   https://docs.ultralytics.com/datasets/detect/coco/

4. OpenCV Documentation.
   https://docs.opencv.org/

5. SQLite Documentation.
   https://www.sqlite.org/docs.html

## 15. Academic Use and Acknowledgments

This repository was developed for academic experimentation
within the Multimedia Databases and Image Processing course.

The implementation is intended for controlled experiments
on local models and authorized image samples.

AI-assisted tools supported implementation, testing,
documentation and presentation preparation. The committed
numerical results were produced through local execution.

The experimental methodology, implementation and limitations
remain subject to academic review.

---

**Multimedia Databases & Image Processing**

Section 2 | Group 09
