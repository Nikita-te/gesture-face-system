# 🖐️ VisionSync: Smart Gesture Tasks, Air Mouse, Air Canvas & Emotion AI

A real-time, browser-based computer vision application built with **Flask**, **OpenCV**, **MediaPipe**, and **X11 XTEST / PyAutoGUI**. This system delivers **multi-profile hand gesture OS automation**, a **touchless Air Mouse**, an **interactive Air Canvas for in-air drawing**, and **real-time facial emotion AI**.

---

## 🌟 Key Features

- **🎮 Smart Hand Gesture Tasks (3 Profiles + Hold-to-Confirm Ring)**:
  - **OS & Media Control**: Volume Up/Down (`pactl`/`wpctl`), Mute Toggle, Play/Pause, Scroll Up/Down, Screenshot Capture (`gnome-screenshot`/X11), Open Browser URL, and Swipe Left/Right for Prev/Next Track.
  - **Presentation & Slides**: Swipe Left/Right for Previous/Next Slide, Scroll, Pause Slideshow, Screenshot, and Window Switching (`Alt+Tab`).
  - **Browser & Reading**: Swipe Left/Right for Prev/Next Browser Tab, Scroll, Zoom In/Out (`Ctrl +` / `Ctrl -`), Screenshot, and Custom URL launch.
  - **Anti-Accidental Triggering**: Discrete actions display an on-screen circular **Hold-to-Confirm** progress arc (`0.45s`) and a live **Action Toast + Execution Log**.
- **🖱️ Touchless Air Mouse**:
  - Move cursor smoothly across your desktop (`1920x1080`) using your index finger inside the active tracking box.
  - **Thumb-Index Pinch** → Left Click, **Three Fingers (Hold)** → Right Click, **Two Fingers Up/Down** → Smooth Scroll, **Fist** → Pause Cursor.
- **🎭 Real-Time Facial Emotion AI**:
  - Uses Google MediaPipe's **FaceLandmarker (52 ARKit Blendshapes)** to classify **Happy 😄**, **Surprised 😲**, **Angry 😠**, **Sad 😢**, **Disgusted 🤢**, **Winking 😉**, and **Neutral 😐** with live confidence & smile meters.
- **🎨 Air Canvas (In-Air Finger Drawing)**:
  - Wave your index finger in the air to draw glowing strokes, hover with two fingers (`✌️`) over the floating top palette to switch colors, erase with a closed fist (`✊`), toggle Dark Blackboard mode, and export PNG artwork.

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend** | Python 3, Flask | Server, MJPEG streaming API, REST endpoints |
| **Hand & Emotion AI** | MediaPipe Tasks | 21-point hand landmarks, gesture classification, 52 facial blendshapes |
| **OS Automation** | `os_controller.py` (X11 XTEST, `pactl`, `wpctl`, `gnome-screenshot`, `webbrowser`) | Reliable cursor, scroll, hotkey, media, audio, and screenshot control |
| **Computer Vision** | OpenCV (`cv2`) | HUD overlays, progress rings, canvas blending, fallback detection |
| **Frontend** | HTML5, CSS3, JavaScript | Responsive dark-mode studio dashboard with live telemetry & action feed |

---

## 🚀 Quick Start Guide

```bash
cd gesture-face-system
./venv/bin/python3 app.py
```

Open **`http://localhost:5000`** in your browser.

---

## 📁 Project Architecture

```
gesture-face-system/
├── app.py                              # Flask server, MJPEG feed & REST endpoints
├── camera.py                           # VisionSystem (Gesture Tasks, Air Mouse, Air Canvas, Emotion AI)
├── os_controller.py                    # Native Linux X11 XTEST & audio/screenshot automation engine
├── face_landmarker.task                # MediaPipe 52-blendshape FaceLandmarker model
├── gesture_recognizer.task             # MediaPipe 21-landmark Hand Gesture model
├── haarcascade_frontalface_default.xml # OpenCV Haar cascade face fallback
├── haarcascade_smile.xml               # OpenCV Haar cascade smile fallback
├── requirements.txt                    # Python dependencies
├── static/css/style.css                # Glassmorphic dark-theme stylesheet
├── templates/index.html                # Web dashboard UI
└── README.md                           # Project documentation
```
