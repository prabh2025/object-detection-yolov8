import mlflow
import dagshub
import time
import logging

logger = logging.getLogger(__name__)

class MLflowLogger:
    def __init__(self):
        try:
            dagshub.init(
                repo_owner='prabh2025',
                repo_name='object-detection-yolov8',
                mlflow=True
            )
            mlflow.set_experiment("object_detection")
            logger.info("MLflow connected to DagsHub!")
        except Exception as e:
            logger.warning(f"MLflow init failed: {e}")
            mlflow.set_tracking_uri("mlflow_runs")
            mlflow.set_experiment("object_detection")

    def log_detection(self, image_name, detections,
                      inference_time, conf_threshold):
        """Log single detection to MLflow"""
        try:
            with mlflow.start_run(
                run_name=f"detect_{image_name}"
            ):
                # Log parameters
                mlflow.log_params({
                    "model": "yolov8n",
                    "conf_threshold": conf_threshold,
                    "image": image_name
                })

                # Count by class
                class_counts = {}
                for det in detections:
                    cls = det['class_name']
                    class_counts[cls] = (
                        class_counts.get(cls, 0) + 1
                    )

                # Log metrics
                mlflow.log_metrics({
                    "total_detections": len(detections),
                    "inference_time_ms": inference_time,
                    "unique_classes": len(class_counts),
                    "avg_confidence": (
                        sum(d['confidence'] for d in detections)
                        / len(detections) if detections else 0
                    )
                })

                # Log class counts
                for cls, count in class_counts.items():
                    mlflow.log_metric(f"count_{cls}", count)

                logger.info(
                    f"Logged to MLflow: "
                    f"{len(detections)} detections"
                )
                return True

        except Exception as e:
            logger.warning(f"MLflow logging failed: {e}")
            return False

    def log_model(self, model_path="yolov8n.pt"):
        """Log model info to MLflow"""
        try:
            with mlflow.start_run(run_name="model_registry"):
                mlflow.log_params({
                    "model_name": "YOLOv8n",
                    "framework": "ultralytics",
                    "task": "object_detection",
                    "classes": 80,
                    "input_size": "640x640"
                })
                mlflow.log_metrics({
                    "map50": 0.372,
                    "map50_95": 0.294,
                    "parameters_million": 3.2
                })
                logger.info("Model logged to MLflow!")
        except Exception as e:
            logger.warning(f"Model logging failed: {e}")