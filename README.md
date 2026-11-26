# 🖐️ VisionSync: Air Canvas & Facial Emotion AI Studio

A real-time, browser-based computer vision application built with **Flask**, **OpenCV**, **MediaPipe**, and **PyAutoGUI**. This system combines an **interactive Air Canvas for in-air drawing**, **deep facial emotion recognition**, touchless mid-air gesture controls, and face tracking.

---

## 🌟 Key Features

- **🎭 Real-Time Facial Emotion AI**:
  - Uses Google MediaPipe's **FaceLandmarker with 52 ARKit Facial Blendshape coefficients** to detect nuanced human expressions in real time.
  - Recognizes: **Happy 😄** (Smile Detection), **Surprised 😲**, **Angry 😠**, **Sad 😢**, **Disgusted 🤢**, **Winking 😉**, and **Neutral 😐**.
  - Dynamic HUD Cyber Box: Automatically colors the face bounding box and displays live confidence scores & smile percentage meters.
- **🎨 Air Canvas (In-Air Finger Drawing)**:
  - ☝️ **Draw Mode**: Wave your index finger in the air to paint fluid neon brush strokes.
  - ✌️ **Hover & Select Mode**: Raise two fingers (peace sign) to move the cursor without drawing, or hover over top virtual palette buttons to switch colors!
  - ✊ **Fist Eraser**: Fold all fingers to instantly rub out drawn strokes in a circular radius.
  - 🔝 **Virtual Touch Palette**: Floating on-screen buttons in the video feed (Cyan, Green, Pink, Yellow, Red, Eraser, Clear).
- **💾 Artwork Export**: Save your in-air drawings directly as downloadable high-resolution PNG images.
- **🤖 Touchless OS & Browser Controls**: Maps gestures to desktop actions (volume controls, page scrolling, media playback, web browser navigation).
- **🌐 Responsive Glassmorphic Web Dashboard**: Live MJPEG video stream with telemetry, real-time emotion meters, smile gauges, and mode toggles.

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend** | Python 3, Flask | Server, MJPEG live streaming API, REST endpoints |
| **Emotion AI & Mesh** | MediaPipe FaceLandmarker | 52 ARKit blendshapes & 478 3D facial landmarks |
| **Air Canvas & HCI** | MediaPipe GestureRecognizer | 21-point hand tracking, air stylus, on-screen touch palette |
| **Computer Vision** | OpenCV (`cv2`) | Face bounding boxes, canvas masking, frame blending |
| **System Automation**| PyAutoGUI, webbrowser | OS keyboard/mouse input & browser events |
| **Frontend** | HTML5, CSS3, JavaScript | Dark glassmorphism dashboard with live telemetry polling |

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10+
- A connected webcam

### 2. Setup
```bash
# Clone the repository
git clone https://github.com/Nikita-te/gesture-face-system.git
cd gesture-face-system

# Activate virtual environment
source venv/bin/activate       # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 3. Run the Application
```bash
python3 app.py
```

### 4. Open in Browser
Navigate to:
```
http://localhost:5000
```

---

## 🎭 Emotions & Gestures Guide

| Expression / Gesture | Action & Classification |
| :--- | :--- |
| 😄 **Smile / Laugh** | **Happy** (Lights up the live Smile Meter!) |
| 😲 **Jaw Open + Eyebrows Raised** | **Surprised** expression detection |
| 😠 **Furrowed Eyebrows** | **Angry / Focused** expression detection |
| 😉 **Wink One Eye** | **Winking** expression detection |
| 😐 **Relaxed Face** | **Neutral** balanced state |
| ☝️ **Index Finger Only** | **Air Canvas Drawing** (draws smooth glowing strokes) |
| ✌️ **Two Fingers (Peace)** | **Hover & Palette Select** (touch top header buttons in air) |
| ✊ **Closed Fist** | **Fist Eraser** (rubs out drawn lines) |

---

## 📁 Project Architecture

```
gesture-face-system/
├── app.py                            # Flask server and REST endpoints
├── camera.py                         # VisionSystem (Emotion AI + Air Canvas + MediaPipe)
├── face_landmarker.task              # MediaPipe 52-blendshape FaceLandmarker model
├── gesture_recognizer.task           # MediaPipe 21-landmark Hand Gesture model
├── haarcascade_frontalface_default.xml # OpenCV Haar cascade face model
├── haarcascade_smile.xml             # OpenCV Haar cascade smile model
├── requirements.txt                  # Pinned dependencies
├── static/
│   └── css/
│       └── style.css                 # Responsive glassmorphism styling
├── templates/
│   └── index.html                    # Web dashboard with emotion meters & canvas controls
└── README.md                         # Documentation & portfolio guide
```

---

## 📄 License
MIT License. Feel free to use and customize for personal or academic projects.
