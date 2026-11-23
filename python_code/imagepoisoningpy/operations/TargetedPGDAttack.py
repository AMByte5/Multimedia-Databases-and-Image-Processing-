"""Targeted L-infinity PGD against an existing YOLOv8 object detection."""
import copy
import math
import numpy as np
import torch
import torch.nn.functional as F
from .AttackImageUtils import AttackImageUtils


def box_iou(boxes, reference):
    left = np.maximum(boxes[..., :2], reference[:2])
    right = np.minimum(boxes[..., 2:], reference[2:])
    intersection = np.maximum(right - left, 0).prod(axis=-1)
    area = np.maximum(boxes[..., 2:] - boxes[..., :2], 0).prod(axis=-1)
    ref_area = np.maximum(reference[2:] - reference[:2], 0).prod()
    return intersection / np.maximum(area + ref_area - intersection, 1e-9)


class TargetedPGDAttack:
    def __init__(self, epsilon, iterations, scorer, seed=42,
                 target_class=0, step_size=2.0, target_confidence=0.5,
                 reference_rgb=None, random_start=True):
        if not 0 <= epsilon <= 255 or iterations < 1:
            raise ValueError('Invalid epsilon or iterations.')
        if not math.isfinite(step_size) or not 0 < step_size <= 64:
            raise ValueError('Step size must be greater than 0 and at most 64 RGB levels.')
        if not 0 < target_confidence <= 1:
            raise ValueError('Target confidence must be in (0, 1].')
        if target_class not in scorer.model.names:
            raise ValueError('Target class is not supported by this model.')
        self.epsilon, self.iterations, self.scorer = epsilon, iterations, scorer
        self.seed, self.target_class = seed, target_class
        self.step_size, self.target_confidence = step_size, target_confidence
        self.reference_rgb, self.random_start = reference_rgb, random_start

    def poisonImage(self, inputPath, outputPath, differencePath):
        original = AttackImageUtils.loadImage(inputPath)
        _, baseline, _ = self.scorer.predict(original)
        sources = [d for d in baseline if d['class_id'] != self.target_class]
        if not sources:
            raise ValueError('No non-target object detected. Choose another image or target class.')
        source = max(sources, key=lambda d: d['confidence'])
        reference = np.array(source['xyxy'])

        def measure(rgb):
            _, detections, _ = self.scorer.predict(rgb)
            matches = [d for d in detections if d['class_id'] == self.target_class
                       and box_iou(np.array(d['xyxy']), reference) >= 0.5]
            return max((d['confidence'] for d in matches), default=0.0)

        before = measure(original)
        if before >= self.target_confidence:
            raise ValueError('The target is already detected at this object. Choose another target class.')
        # Copy model in memory; optimize image pixels only.
        net = copy.deepcopy(self.scorer.model.model).float().eval()
        for parameter in net.parameters():
            parameter.requires_grad_(False)
        device = next(net.parameters()).device
        base = torch.from_numpy(original.copy()).permute(2, 0, 1)[None].to(device).float() / 255
        eps = self.epsilon / 255
        lower, upper = (base - eps).clamp(0, 1), (base + eps).clamp(0, 1)
        height, width = original.shape[:2]
        size = int(self.scorer.imgsz)
        ratio = min(size / height, size / width)
        nh, nw = round(height * ratio), round(width * ratio)
        stride = int(net.stride.max().item())
        dh, dw = (size - nh) % stride, (size - nw) % stride
        padding = (round(dw / 2 - .1), round(dw / 2 + .1),
                   round(dh / 2 - .1), round(dh / 2 + .1))

        def forward(x):
            resized = F.interpolate(x, size=(nh, nw), mode='bilinear', align_corners=False)
            prediction = net(F.pad(resized, padding, value=114 / 255))
            prediction = prediction[0] if isinstance(prediction, tuple) else prediction
            if prediction.ndim != 3 or prediction.shape[1] != len(self.scorer.model.names) + 4:
                raise ValueError('Targeted PGD requires decoded YOLOv8 detection predictions.')
            return prediction

        # Fix anchors at the original object so a target elsewhere does not count.
        with torch.no_grad():
            clean_prediction = forward(base)
            xywh = clean_prediction[0, :4].T.cpu().numpy()
            boxes = np.concatenate((xywh[:, :2] - xywh[:, 2:] / 2,
                                    xywh[:, :2] + xywh[:, 2:] / 2), axis=1)
            boxes[:, [0, 2]] = (boxes[:, [0, 2]] - padding[0]) / ratio
            boxes[:, [1, 3]] = (boxes[:, [1, 3]] - padding[2]) / ratio
            overlap = box_iou(boxes, reference)
            anchors = np.where(overlap >= 0.5)[0]
            if not len(anchors):
                anchors = np.array([overlap.argmax()])
            anchors = torch.as_tensor(anchors, device=device)

        guide = None
        if self.reference_rgb is not None:
            reference_tensor = torch.from_numpy(self.reference_rgb.copy()).permute(2, 0, 1)[None].to(device).float() / 255
            reference_tensor = F.interpolate(reference_tensor, size=base.shape[-2:], mode='bilinear', align_corners=False)
            with torch.no_grad():
                reference_prediction = forward(reference_tensor)[0, 4:]
                best_reference = reference_prediction[self.target_class].topk(min(20, reference_prediction.shape[1])).indices
                guide = reference_prediction[:, best_reference].mean(dim=1).clamp_min(1e-6)
                guide = guide / guide.sum()

        generator = torch.Generator(device=device).manual_seed(self.seed)
        x = base + (torch.rand(base.shape, device=device, generator=generator) * 2 - 1) * eps if self.random_start else base.clone()
        x = torch.maximum(lower, torch.minimum(upper, x))
        best, best_score = original.copy(), before
        best_surrogate = -float('inf')
        self.gradient_steps = 0
        queries = 2
        for iteration in range(self.iterations):
            x = x.detach().requires_grad_(True)
            prediction = forward(x)
            probabilities = prediction[0, 4:, anchors].clamp(1e-6, 1 - 1e-6)
            target = probabilities[self.target_class]
            others = torch.cat((probabilities[:self.target_class], probabilities[self.target_class + 1:]))
            objective = (target.log() + (1 - others.max(dim=0).values).log()).mean()
            if guide is not None:
                distribution = probabilities / probabilities.sum(dim=0, keepdim=True).clamp_min(1e-6)
                objective = .7 * objective + .3 * (guide[:, None] * distribution.log()).sum(dim=0).mean()
            gradient, = torch.autograd.grad(objective, x)
            if not torch.isfinite(gradient).all():
                raise RuntimeError('Non-finite PGD gradient.')
            # Targeted ascent followed by projection to the clean-image epsilon ball.
            x = torch.maximum(lower, torch.minimum(upper, x.detach() + self.step_size / 255 * gradient.sign()))
            candidate = (x[0].permute(1, 2, 0).cpu().numpy() * 255).round().clip(0, 255).astype(np.uint8)
            value = measure(candidate)
            queries += 1
            self.gradient_steps += 1
            surrogate = float(objective.detach())
            if value > best_score or (value == best_score and surrogate > best_surrogate):
                best, best_score, best_surrogate = candidate.copy(), value, surrogate
            print(f'Targeted PGD {iteration + 1}/{self.iterations}: matched target confidence={best_score:.4f}', flush=True)
            if best_score >= self.target_confidence:
                break
        AttackImageUtils.saveResults(original, best, outputPath, differencePath)
        # Verify the actual saved image, including quantization.
        after = measure(AttackImageUtils.loadImage(outputPath))
        queries += 1
        self.report = {
            'target_class_id': self.target_class,
            'target_class_name': self.scorer.model.names[self.target_class],
            'source_detection': source,
            'target_confidence_before': before, 'target_confidence_after': after,
            'required_target_confidence': self.target_confidence,
            'targeted_success': before < self.target_confidence <= after,
            'success_criterion': 'target-class detection at IoU >= 0.5 with the original object',
            'step_size': self.step_size, 'gradient_steps': self.gradient_steps,
            'max_pixel_change': int(np.abs(best.astype(np.int16) - original.astype(np.int16)).max()),
            'norm': 'L-infinity in RGB levels', 'random_seed': self.seed,
            'reference_guidance': 'target-class distribution distilled from selected reference' if guide is not None else 'class target only',
            'random_start': self.random_start,
        }
        return best, queries
