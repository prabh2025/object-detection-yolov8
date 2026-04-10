import gradio as gr
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import time
import sys
import os

sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))
from detector import ObjectDetector
from mlflow_logger import MLflowLogger

# Initialize
print("Loading YOLOv8 model...")
detector = ObjectDetector()
mlflow_logger = MLflowLogger()
mlflow_logger.log_model()
print("Ready!")

def detect_objects(image, conf_threshold=0.5):
    """Main detection function for Gradio"""
    if image is None:
        return None, "Please upload an image!"

    try:
        start = time.time()

        # Convert to PIL
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)

        # Detect and annotate
        annotated_image, detections = (
            detector.detect_and_annotate(image, conf_threshold)
        )

        inference_time = (time.time() - start) * 1000
        class_counts = detector.count_by_class(detections)

        # Log to MLflow
        mlflow_logger.log_detection(
            "gradio_input",
            detections,
            inference_time,
            conf_threshold
        )

        # Build result text
        if not detections:
            result = "## No objects detected!\nTry lowering the confidence threshold."
        else:
            result = f"## 🎯 Detection Results\n\n"
            result += f"**Total Objects:** {len(detections)}\n"
            result += f"**Inference Time:** {inference_time:.1f}ms\n\n"
            result += "### 📊 Objects Found:\n"
            for cls, count in sorted(
                class_counts.items(),
                key=lambda x: x[1],
                reverse=True
            ):
                result += f"- **{cls}**: {count}\n"

            result += "\n### 🔍 Detections:\n"
            for i, det in enumerate(detections[:10]):
                result += (
                    f"{i+1}. **{det['class_name']}** "
                    f"({det['confidence']:.1%} confidence)\n"
                )
            if len(detections) > 10:
                result += f"... and {len(detections)-10} more\n"

        return annotated_image, result

    except Exception as e:
        return image, f"❌ Error: {str(e)}"

# Sample images
examples = [
    ["data/sample_images/sample1.jpg", 0.5],
] if os.path.exists("data/sample_images/sample1.jpg") else []

# Gradio Interface
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    # 🎯 Real-Time Object Detection
    ## YOLOv8 + DeepSORT | NVIDIA-Grade Computer Vision

    Upload any image and watch AI detect objects instantly!
    """)

    with gr.Row():
        with gr.Column():
            input_image = gr.Image(
                label="Upload Image",
                type="pil"
            )
            conf_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.5,
                step=0.05,
                label="Confidence Threshold"
            )
            detect_btn = gr.Button(
                "🔍 Detect Objects",
                variant="primary"
            )

        with gr.Column():
            output_image = gr.Image(
                label="Detection Result"
            )
            output_text = gr.Markdown(
                label="Detection Details"
            )

    detect_btn.click(
        fn=detect_objects,
        inputs=[input_image, conf_slider],
        outputs=[output_image, output_text]
    )

    gr.Markdown("""
    ---
    ### 🛠️ Tech Stack
    **YOLOv8** • **DeepSORT** • **FastAPI** •
    **MLflow** • **Docker** • **GitHub Actions**

    ### 🔗 Links
    - 📊 MLflow: dagshub.com/prabh2025/object-detection-yolov8.mlflow
    - 💻 GitHub: github.com/prabh2025/object-detection-yolov8
    """)

if __name__ == "__main__":
    demo.launch()