# 🖐️ VisionSync: Air Canvas & Gesture Recognition System

A real-time, browser-based computer vision application built with **Flask**, **OpenCV**, **MediaPipe**, and **PyAutoGUI**. This system features an **interactive Air Canvas for in-air finger drawing**, dynamic gesture classification for touchless OS/browser controls, and facial detection.

---

## 🌟 Key Features

- **🎨 Air Canvas (In-Air Drawing)**: Wave your index finger in the air to draw fluid, glowing strokes directly over your webcam stream or on a dark digital blackboard.
- **✋ Intuitive Mid-Air Pen Control**:
  - ☝️ **Draw Mode**: Extend index finger only to paint.
  - ✌️ **Hover / Select Mode**: Raise index + middle fingers (peace sign) to move the cursor without drawing, or hover over top virtual palette buttons to switch colors!
  - ✊ **Fist Eraser**: Fold all fingers to instantly rub out drawn strokes.
  - 🔝 **Virtual Touch Palette**: Floating on-screen buttons in the video feed (Cyan, Green, Pink, Yellow, Red, Eraser, Clear).
- **💾 Artwork Export**: Save your in-air drawings directly as downloadable high-resolution PNG images.
- **⚡ Real-Time Gesture Recognition**: Uses Google MediaPipe to track 21 3D hand landmarks and classify gestures.
- **🤖 Touchless OS & Browser Controls**: Maps gestures to desktop actions (volume controls, page scrolling, media playback, web browser navigation).
- **👁️ OpenCV Face Identification**: Real-time bounding box detection and tracking.
- **🌐 Responsive Glassmorphic Web Dashboard**: Live MJPEG streaming with real-time telemetry, brush size sliders, color swatches, and mode toggles.

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend** | Python 3, Flask | Server, MJPEG streaming API, REST endpoints |
| **Computer Vision** | OpenCV (`cv2`) | Canvas masking/blending, face detection, frame encoding |
| **HCI & Tracking** | Google MediaPipe | 21-point hand landmark tracking & gesture inference |
| **System Automation**| PyAutoGUI, webbrowser | OS keyboard/mouse input & browser events |
| **Frontend** | HTML5, CSS3, JavaScript | Modern dark-mode dashboard with real-time polling |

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

## 🎮 Air Canvas & Gesture Controls

| Gesture | Action in Air Canvas | Action in OS Control Mode |
| :--- | :--- | :--- |
| ☝️ **Index Finger Only** | **Draw in Air** (smooth neon brush strokes) | Scroll Page Down (`pyautogui.scroll(-5)`) |
| ✌️ **Two Fingers (Peace)** | **Hover & Palette Select** (move stylus or pick colors) | Open GitHub in Default Browser |
| ✊ **Closed Fist** | **Fist Eraser** (rub out drawn lines) | Volume Down (`pyautogui.press('volumedown')`) |
| 🖐️ **Open Palm** | Navigation / Pause Drawing | Volume Up (`pyautogui.press('volumeup')`) |
| 👍 **Thumbs Up** | Status Confirmation | Media Play / Pause (`pyautogui.press('playpause')`) |

---

## 📁 Project Architecture

```
gesture-face-system/
├── app.py                            # Flask server and REST endpoints
├── camera.py                         # VisionSystem (Air Canvas engine + MediaPipe + OpenCV)
├── gesture_recognizer.task           # Pre-trained MediaPipe Gesture model
├── haarcascade_frontalface_default.xml # OpenCV Haar cascade model
├── requirements.txt                  # Pinned dependencies
├── static/
│   └── css/
│       └── style.css                 # Responsive glassmorphism styling
├── templates/
│   └── index.html                    # Web dashboard with canvas controls
└── README.md                         # Documentation & portfolio guide
```

---

## 📄 License
MIT License. Feel free to use and customize for personal or academic projects.
