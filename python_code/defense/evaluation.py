def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = lambda x: max(0, x[2] - x[0]) * max(0, x[3] - x[1])
    return intersection / max(area(a) + area(b) - intersection, 1e-9)


def matched(detections, class_id, box):
    return max((d['confidence'] for d in detections if d['class_id'] == class_id
                and iou(d['xyxy'], box) >= 0.5), default=0.0)


def evaluate_pgd(attack, before, after):
    source = attack['source_detection']
    box, target = source['xyxy'], attack['target_class_id']
    threshold = attack['required_target_confidence']
    target_before, target_after = matched(before, target, box), matched(after, target, box)
    source_before = matched(before, source['class_id'], box)
    source_after = matched(after, source['class_id'], box)
    return dict(target_class_name=attack['target_class_name'], source_class_name=source['name'],
                target_before=target_before, target_after=target_after,
                source_before=source_before, source_after=source_after, threshold=threshold,
                target_below_threshold=target_after < threshold,
                target_removed_by_defense=target_before >= threshold and target_after < threshold,
                source_recovered_at_threshold=source_after >= threshold,
                criterion='same object location at IoU >= 0.5; confidence is not accuracy')


def compare_reference(reference, before, after, clean_after):
    return {'matched_objects': [dict(
        class_name=d['name'], reference_confidence=d['confidence'],
        before=matched(before, d['class_id'], d['xyxy']),
        after=matched(after, d['class_id'], d['xyxy']),
        clean_after_defense=matched(clean_after, d['class_id'], d['xyxy'])) for d in reference]}
