# Technical Specification: Text Change Detector

## 1. System Architecture

```mermaid
graph TD
    Video[Video Source] --> Sampler[Frame Sampler (2-5 fps)]
    Sampler --> Cropper[Fixed ROI Crop]
    Cropper --> Model[Text Change Detector (CNN)]
    Model --> Smoother[Temporal Smoothing]
    Smoother --> Events[Change Events (timestamp/frame_id)]
```

## 2. Model Specifications (CPU First)

- **Architecture Type**: Lightweight CNN
- **Core Blocks**: Depthwise Separable Convolutions, Global Average Pooling (GAP)
- **Output**: Binary Classification (Changed / Unchanged)
- **Parameter Limit**: < 1000k (1M)
- **Inference Latency**: < 2 ms per ROI on CPU
- **Memory Footprint**: < 20 MB

## 3. Dataset & Training Strategy

- **Source**: DSText V2 (Download via VimTextSpotter channels)
- **Adaptation Method**: Pseudo-Fixed ROI
  - **Step 1**: Select a text track (same specific UI element or subtitle line).
  - **Step 2**: Collect all bboxes for the track in a video segment.
  - **Step 3**: Calculcate Union BBox + Padding.
  - **Step 4**: Crop this fixed Union ROI from all frames.
- **Split Strategy**:
  - **Train**: 70%
  - **Val**: 15%
  - **Test**: 15%
  - **Constraint**: Split by Track / Video ID. Absolutely NO random frame shuffling to prevent data leakage.
- **Data Format (JSON)**:
  ```json
  {
    "video_id": "string",
    "track_id": "string",
    "frame_id": "int",
    "roi_image": "path/to/roi_X.png",
    "label": 0 or 1 (0=unchanged, 1=changed)
  }
  ```

## 4. Evaluation Metrics

1.  **Recall (Changed Events)**: Critical. Missing a change is worse than a false alarm.
2.  **False Positives / Minute**: Stability metric.
3.  **First Change Localization Error**: Measured in **Frames**. (Abs(ObservedFrame - TrueFrame)).

## 5. Development Environment

- **Training**: Runpod (Dockerized).
- **Docker Image**: `runpod/pytorch:2.4.0-py3.11-cuda12.4.1` (PyTorch 2.4, CUDA 12.4).
- **Framework**: PyTorch.
- **Ops**: Docker.
