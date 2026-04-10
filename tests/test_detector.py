import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))

from src.detector import ObjectDetector
from PIL import Image
import numpy as np

def test_detector_loads():
    """Test model loads successfully"""
    detector = ObjectDetector()
    assert detector.model is not None
    print("✅ Detector loaded!")

def test_detect_returns_list():
    """Test detection returns list"""
    detector = ObjectDetector()
    # Create dummy black image
    image = Image.fromarray(
        np.zeros((640, 640, 3), dtype=np.uint8)
    )
    detections = detector.detect(image)
    assert isinstance(detections, list)
    print(f"✅ Detection works! Found: {len(detections)}")

def test_count_by_class():
    """Test class counting"""
    detector = ObjectDetector()
    detections = [
        {'class_name': 'person', 'confidence': 0.9,
         'bbox': [0,0,100,100], 'class_id': 0},
        {'class_name': 'person', 'confidence': 0.8,
         'bbox': [100,100,200,200], 'class_id': 0},
        {'class_name': 'car', 'confidence': 0.7,
         'bbox': [200,200,300,300], 'class_id': 2},
    ]
    counts = detector.count_by_class(detections)
    assert counts['person'] == 2
    assert counts['car'] == 1
    print("✅ Class counting works!")

def test_model_info():
    """Test model has correct classes"""
    detector = ObjectDetector()
    assert len(detector.model.names) == 80
    assert 'person' in detector.model.names.values()
    print("✅ Model has 80 COCO classes!")