# YOLO Object Detection (Video)

A real-time object detection app that runs YOLO26s on uploaded videos and returns an annotated output video, served through a Gradio interface. Detects all 80 COCO object classes — people, vehicles, animals, and everyday objects — out of the box.

## How It Works

```
Video Upload → Frame-by-Frame YOLO Inference → Bounding Box + Label Drawing → Annotated Output Video
```

1. **Model Loading** — A pretrained `YOLO26s` model (Ultralytics) loads once at startup rather than per-frame, avoiding redundant model initialization overhead during inference.
2. **Frame Processing** — Each frame is read via OpenCV (`cv2.VideoCapture`), run through YOLO inference (`imgsz=640`, `conf=0.25`), and bounding boxes + class labels are drawn directly onto the frame.
3. **Video Reconstruction** — Annotated frames are written back into an output `.mp4` using `cv2.VideoWriter`, preserving the original resolution and FPS so the output matches the input format.
4. **Interface** — A single-function Gradio `Interface` takes a video in and returns the annotated video out, with no manual setup beyond uploading a file.

## Why YOLO26s

YOLO26s was chosen over larger variants (m/l/x) specifically to fit Google Colab's free-tier GPU constraints — it's a deliberate accuracy-for-speed tradeoff rather than a default choice. The `imgsz=640` and `conf=0.25` settings reflect the same reasoning: a balance between detection quality and frame-by-frame throughput on limited hardware, tunable depending on the deployment target.

## Tech Stack

| Category | Tools |
|---|---|
| Detection Model | YOLO26s (Ultralytics) |
| Video I/O | OpenCV |
| Frontend | Gradio |
| Runtime | Google Colab (GPU) |

## Setup

### 1. Clone the repo
```bash
git clone https://github.com/GattugariSreekar/yolo-object-detection-video.git
cd yolo-object-detection-video
```

### 2. Install dependencies
```bash
pip install -U ultralytics gradio opencv-python
```

### 3. Get the model weights

This project expects a `yolo26s.pt` weights file. Ultralytics auto-downloads standard YOLO weights on first use, or you can manually grab one from the [Ultralytics models page](https://docs.ultralytics.com/models/) and place it in your working directory.

### 4. Run

Open the notebook in Jupyter or Colab and run all cells. A GPU runtime is recommended — CPU inference on video will be noticeably slower. Gradio launches with both a local and a shareable link.

## Usage

1. Upload a video file through the Gradio interface.
2. Processing runs frame-by-frame; total frame count and elapsed time print to the console.
3. View or download the annotated output video with bounding boxes and confidence scores on every detected object.

## Performance Notes

- Inference speed scales with video length and resolution. Short, lower-resolution clips run comfortably on a free Colab GPU; long or high-resolution video will be noticeably slower.
- The `conf=0.25` confidence threshold is a tunable tradeoff — lower it to catch more detections at the cost of false positives, raise it for stricter, higher-confidence results.

## Possible Extensions

- Per-class filtering (e.g., detect only people or only vehicles)
- Real-time webcam input instead of file upload
- Export detection counts/statistics as structured data alongside the video
- Swap in a larger YOLO variant when running outside Colab's free-tier GPU limits, for higher accuracy
