# MultimediaDB_Section2_G09

Targeted adversarial PGD against YOLOv8n and preprocessing defense.
Section 2, Group 09. Prepared for local review before GitHub submission.

## Contents

- java_code/: Java image perturbation baselines and build instructions.
- python_code/: targeted PGD, other attack modules, defense web app, evaluation,
  reproducibility tools, numeric evidence, and report/video source scripts.
- report.pdf: methods, measured results, limitations, and reproduction instructions.
- 45sec_video.mp4: exactly 45 seconds, actual screen demo with the source audio preserved.
- images/: only the two raw original/attacked/repaired examples used in the report.
  No boxes, class labels or text are drawn on these image files.

Scores in image filenames follow the requested format but are YOLO confidence,
not classification accuracy or mAP. Target and repair scores refer to detections
overlapping the original object at IoU >= 0.5. Numeric precision is retained in
python_code/evaluation/results.json. Both PGD repaired samples now recover the original class above 0.50. The actual
screen demo is retimed from 47.13 seconds to 45 seconds, with source audio preserved.

## Running

See java_code/README.md and python_code/README.md. Java 21 and Python 3.12 were
used. Model weights and virtual environments are intentionally excluded; supply
YOLOv8n locally as explained in python_code/models/README.md.

## Before pushing

Repository: https://github.com/AMByte5/Multimedia-Databases-and-Image-Processing-
The contents of this folder form the repository root; the submission group is G09. Review the report and video first.
Do not add your full dataset or model weights. Invite JALAKL (jihad.alakl@ua.edu.lb)
using GitHub repository access settings, then send the invitation link in Teams
with your presentation request. This package does not send invitations or messages.

Per the provided instructions: November 26 presentation requests were to be sent
November 21; December 3 presentation requests are to be sent November 28, 2026.
Confirm arrangements directly with the instructor. No presentation is scheduled.

The supplied images are user-provided project samples; their original source and
reuse rights were not documented in the project. Confirm permission before making
the repository public. No additional dataset images are included.

## Technical references

- Madry et al., Towards Deep Learning Models Resistant to Adversarial Attacks:
  https://arxiv.org/abs/1706.06083
- Official YOLOv8 documentation: https://docs.ultralytics.com/models/yolov8/
- Official COCO class documentation: https://docs.ultralytics.com/datasets/detect/coco/
