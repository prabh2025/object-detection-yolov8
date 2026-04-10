from ultralytics import YOLO
import numpy as np
from PIL import Image
import cv2
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ObjectDetector:
    def __init__(self, model_path="yolov8n.pt"):
        logger.info(f"Loading YOLOv8 model: {model_path}")
        self.model = YOLO(model_path)
        self.model_name = model_path
        logger.info("Model loaded successfully!")

    def detect(self, image, conf_threshold=0.5):
        """
        Detect objects in image
        Returns: detections list with bbox, class, confidence
        """
        # Run inference
        results = self.model(image, conf=conf_threshold)

        detections = []
        for result in results:
            boxes = result.boxes
            for box in boxes:
                # Get coordinates
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                confidence = float(box.conf[0])
                class_id = int(box.cls[0])
                class_name = self.model.names[class_id]

                detections.append({
                    'bbox': [x1, y1, x2, y2],
                    'confidence': round(confidence, 3),
                    'class_id': class_id,
                    'class_name': class_name
                })

        logger.info(f"Detected {len(detections)} objects")
        return detections

    def detect_and_annotate(self, image, conf_threshold=0.5):
        """
        Detect objects and draw bounding boxes on image
        Returns: annotated image + detections
        """
        # Convert PIL to numpy if needed
        if isinstance(image, Image.Image):
            image_np = np.array(image)
        else:
            image_np = image

        # Run detection
        results = self.model(image_np, conf=conf_threshold)
        detections = self.detect(image_np, conf_threshold)

        # Draw annotations
        annotated = results[0].plot()

        # Convert back to PIL
        annotated_pil = Image.fromarray(
            cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)
        )

        return annotated_pil, detections

    def count_by_class(self, detections):
        """Count detections by class"""
        counts = {}
        for det in detections:
            cls = det['class_name']
            counts[cls] = counts.get(cls, 0) + 1
        return counts

if __name__ == "__main__":
    # Test detector
    detector = ObjectDetector()
    print("Detector initialized!")
    print(f"Classes: {list(detector.model.names.values())[:10]}")