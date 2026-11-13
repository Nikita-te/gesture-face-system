# 🖐️ VisionSync: Gesture & Face Recognition System

A real-time, browser-based computer vision application built with **Flask**, **OpenCV**, **MediaPipe**, and **PyAutoGUI**. This system combines facial detection and tracking with dynamic hand gesture classification to deliver touchless human-computer interaction (HCI).

---

## 🌟 Key Features

- **⚡ Real-Time Hand Gesture Detection**: Uses Google MediaPipe to track 21 3D hand landmarks and classify gestures (Peace/V-sign, Open Palm, Fist, Pointing, Thumbs Up).
- **🤖 Touchless OS & Browser Control**: Employs `pyautogui` and `webbrowser` to map recognized gestures to desktop shortcuts (volume controls, scroll, media playback, web navigation).
- **👁️ OpenCV Face Identification & Tracking**: Real-time multi-face bounding box detection with HUD telemetry overlay.
- **🌐 Responsive Web Streaming Dashboard**: Live MJPEG video stream rendered directly in a sleek, glassmorphic dark-mode web interface.
- **⚙️ Pipeline Controls & Anti-Spam Debounce**: Toggle between Combined, Gestures-Only, or Face-Only modes on the fly with built-in action cooldowns to prevent erratic triggering.

---

## 🛠️ Tech Stack

| Component | Technology | Purpose |
| :--- | :--- | :--- |
| **Backend** | Python 3, Flask | Server, streaming API, REST endpoints |
| **Computer Vision** | OpenCV (`cv2`) | Face detection, frame encoding & transformation |
| **HCI & Tracking** | Google MediaPipe | 21-point hand landmark tracking |
| **System Automation**| PyAutoGUI, webbrowser | OS keyboard/mouse input & browser events |
| **Frontend** | HTML5, CSS3, JavaScript | Responsive dark-mode dashboard with telemetry polling |

---

## 🚀 Quick Start Guide

### 1. Prerequisites
- Python 3.10+
- A connected webcam

### 2. Clone & Setup
```bash
# Clone the repository
git clone https://github.com/Nikita-te/gesture-face-system.git
cd gesture-face-system

# Create and activate virtual environment
python3 -m venv venv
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

## 🎮 Gesture Cheat Sheet

| Gesture | Finger State | Action Triggered |
| :--- | :--- | :--- |
| ✌️ **Peace / V Sign** | Index & Middle Up | Opens GitHub in Default Browser |
| 🖐️ **Open Palm** | All 5 Fingers Extended | Volume Up (`pyautogui.press('volumeup')`) |
| ✊ **Fist** | All Fingers Folded | Volume Down (`pyautogui.press('volumedown')`) |
| ☝️ **Pointing** | Index Extended | Scroll Page Down (`pyautogui.scroll(-5)`) |
| 👍 **Thumbs Up** | Thumb Extended Only | Media Play / Pause (`pyautogui.press('playpause')`) |

---

## 📁 Project Architecture

```
gesture-face-system/
├── app.py                  # Flask server and MJPEG streaming generator
├── camera.py               # VisionSystem class (OpenCV + MediaPipe pipeline)
├── requirements.txt        # Pinned project dependencies
├── static/
│   └── css/
│       └── style.css       # Responsive dark-theme dashboard stylesheet
├── templates/
│   └── index.html          # Web dashboard layout with telemetry polling
└── README.md               # Documentation and usage guide
```

---

## 📄 License
MIT License. Feel free to use and customize for personal or academic projects.
