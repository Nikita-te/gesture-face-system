# 🖐️ Gesture & Face Recognition System (VisionSync AI Studio)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-3.x-black?logo=flask)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green?logo=opencv)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Tasks%20AI-orange)
![License](https://img.shields.io/badge/License-MIT-purple)

A real-time **Gesture, Face & Emotion Recognition** web application built with **Flask**, **OpenCV**, **MediaPipe**, **X11 XTEST**, and **PyAutoGUI**. It combines **touchless OS & browser automation**, a **virtual Air Mouse**, an **in-air Air Canvas drawing studio**, and **real-time facial emotion detection** inside a responsive dark-mode browser dashboard.

---

## 📋 Overview

- **Hand Gesture Detection & OS Control**: 21-point 3D hand landmark tracking via Google MediaPipe (`RunningMode.VIDEO`) powering 3 switchable task profiles (**OS & Media**, **Presentation**, **Browser**) with dynamic **Swipe Left/Right** detection and an anti-accidental **Hold-to-Confirm** progress ring.
- **Touchless Air Mouse**: Move the desktop cursor smoothly with your index finger, pinch thumb + index to left-click, hold three fingers to right-click, and scroll with two fingers.
- **Air Canvas (In-Air Drawing)**: Wave your index finger in front of the camera to paint smooth neon strokes, hover with two fingers (`✌️`) over the floating top palette to switch colors, erase with a closed fist (`✊`), toggle Dark Blackboard mode, and export artwork as PNG.
- **Face Tracking & Emotion AI**: Tracks 478 facial landmarks and 52 ARKit blendshapes (`FaceLandmarker`) to classify **Happy 😄**, **Surprised 😲**, **Angry 😠**, **Sad 😢**, **Disgusted 🤢**, **Winking 😉**, and **Neutral 😐** with live confidence & smile meters, plus OpenCV Haar Cascade fallback.
- **Low-Latency Camera Pipeline**: Dedicated zero-buffer background stream reader (`ZeroLagStreamReader`) supporting both **local webcams** and **wireless IP Webcam streams** (`http://<phone-ip>:8080/video`), with `RunningMode.VIDEO` tracking, downscaled `320x240` inference, and live camera switching from the UI.

---

## 🛠️ Tech Stack

| Layer | Technologies |
| :--- | :--- |
| **Backend & Streaming** | Python 3, Flask (`multipart/x-mixed-replace` MJPEG), REST JSON APIs |
| **Computer Vision & AI** | MediaPipe Tasks (`GestureRecognizer`, `FaceLandmarker`), OpenCV (`cv2`), NumPy |
| **OS & Browser Automation** | `os_controller.py` (`python-xlib` XTEST, `PyAutoGUI`, `pactl`/`wpctl`, `gnome-screenshot`, `webbrowser`) |
| **Frontend Dashboard** | HTML5, CSS3 (Glassmorphic Dark UI), Vanilla JavaScript |

---

## 🎮 Supported Modes & Gestures

### 1. Gesture Tasks (`OS & Media`, `Presentation`, `Browser`)
| Gesture | OS & Media | Presentation | Browser |
| :--- | :--- | :--- | :--- |
| 👍 **Thumbs Up** | Volume Up (`+5%`) | Next Slide (`Right`) | Next Tab (`Ctrl+Tab`) |
| 👎 **Thumbs Down** | Volume Down (`-5%`) | Previous Slide (`Left`) | Previous Tab (`Ctrl+Shift+Tab`) |
| 👋 **Swipe Left / Right** | Prev / Next Track | Prev / Next Slide | Prev / Next Tab |
| ☝️ **Index Up** | Scroll Up | Scroll Up | Scroll Up |
| ✌️ **Peace Sign** | Scroll Down | Scroll Down | Scroll Down |
| 🖐️ **Open Palm (Hold)** | Play / Pause Media | Pause (`Space`) | Zoom In (`Ctrl +`) |
| ✊ **Closed Fist (Hold)** | Mute / Unmute Audio | — | Zoom Out (`Ctrl -`) |
| 3️⃣ **Three Fingers (Hold)** | Take Screenshot | Take Screenshot | Take Screenshot |
| 🤟 **Rock / Love (Hold)** | Open Custom URL | Switch Window (`Alt+Tab`) | Open Custom URL |

### 2. Touchless Air Mouse
- **☝️ Index Finger Move**: Smooth cursor movement inside the tracking zone
- **🤏 Thumb–Index Pinch**: Left Click
- **3️⃣ Three Fingers (Hold)**: Right Click
- **✌️ Peace (Up / Down)**: Smooth Scroll
- **✊ Closed Fist**: Pause Cursor

### 3. Air Canvas (Draw in Air)
- **☝️ Index Finger Only**: Draw glowing strokes in mid-air
- **✌️ Two Fingers**: Hover / Touch top floating palette to switch colors (`Cyan`, `Green`, `Pink`, `Yellow`, `Red`, `Erase`, `Clear`)
- **✊ Closed Fist**: Circular Fist Eraser
- **💾 Export**: Download drawing anytime as `air_drawing.png`

---

## 🚀 Quick Start

### 1. Clone & Install
```bash
git clone https://github.com/Nikita-te/gesture-face-system.git
cd gesture-face-system

python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run the Application
```bash
# Default camera source (or set CAMERA_SOURCE=0 for local laptop webcam)
CAMERA_SOURCE=0 python3 app.py
```
Then open **`http://localhost:5000`** in your browser.

> **Tip (Phone IP Webcam):** Enter `http://<your-phone-ip>:8080/video` directly in the **📷 Camera Source** bar on the dashboard (or click **Laptop Cam** to switch back to webcam `0` anytime).

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Main web dashboard |
| `/video_feed` | `GET` | Live MJPEG stream (`no-store`, zero-buffer headers) |
| `/api/status` | `GET` | Real-time telemetry (gesture, emotion, FPS, latency, volume, action log) |
| `/api/mode` | `POST` | Switch mode (`drawing`, `gesture_only`, `air_mouse`, `emotion`, `all`) |
| `/api/gesture/profile` | `POST` | Switch gesture profile (`os_media`, `presentation`, `browser`) |
| `/api/gesture/url` | `POST` | Set custom URL for browser-launch gesture |
| `/api/camera/source` | `POST` | Switch camera source (`0` or IP camera URL) |
| `/api/camera/optimize_ipcam` | `POST` | Apply `640x480` low-latency preset to IP Webcam server |
| `/api/canvas/*` | `POST`/`GET` | Color, brush size, blackboard toggle, clear, and PNG download |

---

## 📁 Project Structure

```
gesture-face-system/
├── app.py                              # Flask application & MJPEG/REST endpoints
├── camera.py                           # VisionSystem (ZeroLagStreamReader, Air Canvas, Air Mouse, Emotion AI)
├── os_controller.py                    # Linux X11 XTEST, audio, screenshot & browser controller
├── face_landmarker.task                # MediaPipe FaceLandmarker model (52 blendshapes)
├── gesture_recognizer.task             # MediaPipe Hand GestureRecognizer model
├── haarcascade_frontalface_default.xml # OpenCV Haar cascade face fallback
├── haarcascade_smile.xml               # OpenCV Haar cascade smile fallback
├── requirements.txt                    # Python dependencies
├── LICENSE                             # MIT License
├── static/css/style.css                # Responsive dark-mode studio styles
└── templates/index.html                # Interactive web dashboard
```

---

## 📄 License

Licensed under the [MIT License](LICENSE).
