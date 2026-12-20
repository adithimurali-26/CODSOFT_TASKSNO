# Face Detection & Recognition (CodSoft AI Internship — Task 5)

A web-based **Face Detection and Face Comparison** application built with **Python**, **MediaPipe**, **OpenCV (SFace)**, and **Streamlit**.

> **Note on folder naming:** In the `CODSOFT_TASKSNO` repository, this project is located in `Task_1_Face_Detection_and_Recognition/` and implements **CodSoft AI Internship Catalog Task 5: Face Detection and Recognition**.

---

## Features

1. **Image Face Detection (`face_detector.py`)**
   - Upload `JPG`, `JPEG`, or `PNG` images.
   - Detects faces using Google MediaPipe's **BlazeFace** (`mediapipe.tasks.python.vision.FaceDetector`).
   - Supports **Standard** (single-pass) and **Group-photo boost** (2×2 overlapping tiles + Non-Maximum Suppression) modes.
   - Draws numbered green bounding boxes with confidence percentages, displays face count, shows original vs. annotated images side by side, and provides a bounding-box coordinate table.
   - Handles images with multiple faces or zero faces gracefully.

2. **Video Face Detection (`video_processor.py`)**
   - Upload `MP4`, `MOV`, or `AVI` videos.
   - Streams frames sequentially through the MediaPipe detector (reusing a single detector instance).
   - Displays video statistics (duration, FPS, resolution, frames processed, max faces in a single frame, total per-frame detections).
   - Outputs an annotated MP4 video (`avc1` / `mp4v`) with in-browser playback and a download button.
   - Handles videos with no detectable faces or invalid/corrupted files cleanly.

3. **Face Recognition & Comparison (`face_comparator.py`)**
   - Compares two uploaded face images (`JPG`, `JPEG`, `PNG`) using **OpenCV SFace** (`cv2.FaceRecognizerSF`, 128-D L2-normalized embeddings).
   - Computes cosine similarity against SFace's published threshold (`0.363`, adjustable via slider).
   - Enforces single-face validation by default, with an optional toggle to auto-select the largest face when multiple faces are present.
   - Processes all images and embeddings strictly in memory (nothing is persisted to disk).

---

## Technologies Used

- **Python** (3.10+ recommended; tested on Python 3.11)
- **Streamlit** (`>=1.32.0,<2.0.0`) — interactive web UI
- **MediaPipe** (`>=0.10.14,<2.0.0`) — BlazeFace short-range face detection
- **OpenCV** (`opencv-python>=4.9.0,<6.0.0`) — image/video I/O, annotation, and `FaceRecognizerSF`
- **NumPy** (`>=1.26.0,<3.0.0`) — array operations and cosine similarity
- **Pandas** (`>=2.2.0,<3.0.0`) — detection coordinate table

---

## Project Structure

```text
Task_1_Face_Detection_and_Recognition/
├── .streamlit/
│   └── config.toml          # Streamlit light theme configuration
├── .gitignore               # Excludes venvs, caches, and downloaded model binaries
├── app.py                   # Streamlit web application (Tabs 1, 2, and 3)
├── face_detector.py         # MediaPipe BlazeFace detector + multi-tile NMS
├── video_processor.py       # Frame-by-frame video face detection & MP4 export
├── face_comparator.py       # OpenCV SFace embedding extraction & cosine comparison
├── requirements.txt         # Direct Python dependencies
└── README.md                # Project documentation
```

---

## Installation & Setup (Fresh Clone)

### 1. Clone the repository and enter the task folder
```bash
git clone https://github.com/adithimurali-26/CODSOFT_TASKSNO.git
cd CODSOFT_TASKSNO/Task_1_Face_Detection_and_Recognition
```

### 2. Create and activate a virtual environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Launch the application
```bash
streamlit run app.py
```
Then open the local URL printed in the terminal (by default `http://localhost:8501`).

---

## Model Setup

Model weight files (`*.tflite`, `*.onnx`) are excluded from Git via `.gitignore` to keep the repository lightweight. Both models are **downloaded automatically** into `models/` on first use:

1. **MediaPipe BlazeFace (`blaze_face_short_range.tflite`)**
   - Saved to: `models/blaze_face_short_range.tflite`
   - Source: `https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite`
2. **OpenCV SFace (`face_recognition_sface_2021dec.onnx`)**
   - Saved to: `models/face_recognition_sface_2021dec.onnx`
   - Source: `https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx`

If you are running in an offline or restricted network environment, download both files manually from the URLs above and place them in `Task_1_Face_Detection_and_Recognition/models/`.

---

## Usage Guide

- **Sidebar Settings:** Adjust **Min Confidence** (`0.10`–`0.95`, default `0.50`) and **Detection Mode** (`Standard` vs. `Group-photo boost`).
- **Tab 1 — Image Face Detection:** Upload a `JPG`, `JPEG`, or `PNG` file. View the detected face count, side-by-side original/annotated images, and expandable bounding-box coordinates.
- **Tab 2 — Video Face Detection:** Upload an `MP4`, `MOV`, or `AVI` video and click **Detect Faces in Video**. Review detection statistics, preview the processed video, and click **Download Processed Video (MP4)**. *(Tip: `Standard` mode is fastest for video.)*
- **Tab 3 — Face Comparison:** Upload two face images (`JPG`, `JPEG`, `PNG`). Optionally enable multi-face auto-selection or adjust the cosine similarity threshold (`0.363` default). Results appear automatically once both images are uploaded.

---

## Troubleshooting

- **`cv2.FaceRecognizerSF is not available`:** Ensure `opencv-python>=4.9.0` is installed (and not an older version or `opencv-python-headless` build missing DNN/face modules). Reinstall with `pip install --upgrade opencv-python`.
- **Model download fails (SSL or proxy error):** Both `face_detector.py` and `face_comparator.py` fall back to `curl` if `urllib` fails. If downloads still fail, manually download the `.tflite` and `.onnx` files from the URLs in **Model Setup** into `models/`.
- **Video playback issues in browser:** The processor attempts `avc1` (H.264) first and falls back to `mp4v`. If a browser cannot play `mp4v` inline, use the **Download Processed Video (MP4)** button and open it in a local media player (e.g., VLC).
- **Port 8501 already in use:** Run on another port with `streamlit run app.py --server.port 8502`.
- **No faces detected:** Lower **Min Confidence** in the sidebar or enable **Group-photo boost (multi-tile)** mode.
