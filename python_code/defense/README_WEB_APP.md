# Image repair and assessment

Attack status and repair are separate. Exact matches to recorded outputs identify
local attack provenance. Unknown images are not labeled as attacked, but Automatic
mode now applies real noise repair. Recorded original inputs and an identical
supplied reference stay unchanged. Assess-only is the explicit no-change option.

On an attack result, click Defend this attack: it passes the RAW attacked pixels
directly. If a local YOLO visualization is uploaded, exact matching resolves it
back to its raw attack before repair. Unmatched visualizations cannot be repaired
reliably; upload the raw attacked PNG without bounding boxes or text.

PGDDefense: Gaussian radius 2 then JPEG quality 75. GridDefense: estimate 32x32
piecewise-constant RGB offsets from robust tile-boundary jumps, solve a regularized
least-squares problem, subtract estimated offsets (bounded to 32), then JPEG 75.
GridDefense uses only the attacked image. It is intended for the project's SPSA
and NES grid perturbations. PatchDefense inpaints known checkerboard colors.

Every result reports whether repair ran, whether pixels changed, maximum change,
and changed-channel fraction. A recorded original input or optional supplied
reference enables same-class/IoU>=0.5 recovery evaluation. A higher unrelated
maximum confidence is not recovery. Filters can fail; the UI reports zero matches
as failed repair. The original model's predictions are references, not ground truth.

Verified PGD car recovery: 0 to 0.95549; giraffe: 0 to 0.83127. Both target
detections fall below 0.50. In the additional user SPSA test, the original model
class (dog, even though the photograph depicts a lion) recovers from 0 to 0.56674.
The defense cannot establish correct ground truth when the clean model is wrong.
