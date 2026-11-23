
import numpy as np


class YoloScorer:

    def __init__(
        self,
        model,
        confidence=0.001,
        imgsz=640,
        class_id=None,
        device="cpu"
    ):
        self.model = model
        self.confidence = confidence
        self.imgsz = imgsz
        self.class_id = class_id
        self.device = device

    def predict(self, rgb):

        rgb = np.asarray(rgb)

        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("Expected RGB image with 3 channels.")

        rgb = np.clip(rgb, 0, 255).astype(np.uint8)

        # Convert RGB to BGR for Ultralytics.
        bgr = np.ascontiguousarray(rgb[:, :, ::-1])

        results = self.model.predict(
            source=bgr,
            conf=self.confidence,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
            save=False
        )

        result = results[0]

        if result.boxes is None:
            raise ValueError(
                "No detection boxes returned. "
                "Check that you loaded YOLO detection weights."
            )

        detections = []

        for box in result.boxes:

            cls = int(box.cls[0].item())

            confidence = float(box.conf[0].item())

            detections.append({
                "class_id": cls,
                "name": str(result.names[cls]),
                "confidence": confidence,
                "xyxy": box.xyxy[0].cpu().tolist()
            })

        detections.sort(
            key=lambda d: d["confidence"],
            reverse=True
        )

        selected = [
            d for d in detections
            if self.class_id is None
            or d["class_id"] == self.class_id
        ]

        best_confidence = max(
            (d["confidence"] for d in selected),
            default=0.0
        )

        return best_confidence, detections, result

    def __call__(self, rgb):
        return self.predict(rgb)[0]

    def print_detections(self, rgb):

        _, detections, _ = self.predict(rgb)

        print("\n===== YOLO DETECTIONS =====")

        if not detections:
            print("No objects detected.")
            return

        for detection in detections:

            print(
                f'{detection["name"]}: '
                f'{detection["confidence"]:.4f} '
                f'Box: {detection["xyxy"]}'
            )
