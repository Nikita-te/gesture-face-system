import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import webbrowser
import time
import math
import os
import logging
import subprocess
import shutil

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VisionSystem")

# Safe PyAutoGUI import with graceful fallback
HAS_PYAUTOGUI = False
try:
    import pyautogui
    pyautogui.PAUSE = 0.05
    pyautogui.FAILSAFE = True
    HAS_PYAUTOGUI = True
    logger.info("PyAutoGUI initialized successfully.")
except (Exception, SystemExit) as e:
    logger.warning(f"PyAutoGUI not available ({e}). Using native system commands.")

# Standard 21-point Hand Landmark Connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (9, 10), (10, 11), (11, 12),           # Middle
    (13, 14), (14, 15), (15, 16),          # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17), (0, 9), (0, 13) # Palm
]

class VisionSystem:
    def __init__(self, camera_index=0):
        self.camera_index = camera_index
        self.cap = cv2.VideoCapture(self.camera_index)
        self.is_camera_open = self.cap.isOpened()
        
        if self.is_camera_open:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
            self.cap.set(cv2.CAP_PROP_FPS, 30)
            logger.info("Webcam initialized successfully.")
        else:
            logger.warning("Camera could not be opened. Fallback test frame will be rendered.")

        # MediaPipe Tasks GestureRecognizer Setup
        model_path = os.path.join(os.path.dirname(__file__), 'gesture_recognizer.task')
        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.GestureRecognizerOptions(
            base_options=base_options,
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6
        )
        self.gesture_recognizer = vision.GestureRecognizer.create_from_options(options)

        # OpenCV Face Detection Setup (Haar Cascade)
        local_cascade = os.path.join(os.path.dirname(__file__), 'haarcascade_frontalface_default.xml')
        if os.path.exists(local_cascade):
            cascade_path = local_cascade
        else:
            cascade_path = getattr(cv2.data, 'haarcascades', '') + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        # Telemetry State
        self.current_gesture = "None"
        self.faces_detected = 0
        self.fps = 0.0
        self.prev_time = time.time()
        
        # Action debouncing and controls
        self.last_action_time = 0
        self.action_cooldown = 1.3  # seconds
        self.actions_enabled = True
        self.mode = 'all'  # 'all', 'gesture_only', 'face_only'

    def _draw_hand_landmarks(self, frame, landmarks):
        """Renders hand skeleton connections and joints on the video frame."""
        h, w, _ = frame.shape
        points = []
        for lm in landmarks:
            cx, cy = int(lm.x * w), int(lm.y * h)
            points.append((cx, cy))

        # Draw connection lines
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(frame, points[start_idx], points[end_idx], (0, 230, 255), 2)

        # Draw landmark nodes
        for pt in points:
            cv2.circle(frame, pt, 4, (0, 255, 128), -1)
            cv2.circle(frame, pt, 2, (255, 255, 255), -1)

    def _trigger_action(self, gesture_name):
        """Triggers desktop or browser action if actions are enabled and cooldown elapsed."""
        if not self.actions_enabled:
            return

        now = time.time()
        if now - self.last_action_time < self.action_cooldown:
            return

        self.last_action_time = now
        try:
            if gesture_name in ("Victory", "Peace (V Sign)"):
                logger.info("Action: Opening Web Browser")
                webbrowser.open_new_tab("https://github.com")
            elif gesture_name in ("Pointing_Up", "Pointing"):
                logger.info("Action: Scroll Down")
                if HAS_PYAUTOGUI:
                    pyautogui.scroll(-5)
            elif gesture_name in ("Open_Palm", "Open Palm"):
                logger.info("Action: Volume Up")
                if HAS_PYAUTOGUI:
                    pyautogui.press("volumeup")
                elif shutil.which("amixer"):
                    subprocess.run(["amixer", "-D", "pulse", "sset", "Master", "5%+"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                elif shutil.which("wpctl"):
                    subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "5%+"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif gesture_name in ("Closed_Fist", "Fist"):
                logger.info("Action: Volume Down")
                if HAS_PYAUTOGUI:
                    pyautogui.press("volumedown")
                elif shutil.which("amixer"):
                    subprocess.run(["amixer", "-D", "pulse", "sset", "Master", "5%-"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                elif shutil.which("wpctl"):
                    subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", "5%-"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            elif gesture_name in ("Thumb_Up", "Thumbs Up"):
                logger.info("Action: Media Play/Pause")
                if HAS_PYAUTOGUI:
                    pyautogui.press("playpause")
        except Exception as e:
            logger.error(f"Action trigger error: {e}")

    def _draw_hud(self, frame):
        """Draws a sleek overlay HUD with telemetry on the video frame."""
        # Top banner background
        cv2.rectangle(frame, (10, 10), (320, 110), (20, 20, 25), -1)
        cv2.rectangle(frame, (10, 10), (320, 110), (50, 60, 75), 1)

        # Status text
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 200), 2)
        cv2.putText(frame, f"Gesture: {self.current_gesture}", (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 2)
        cv2.putText(frame, f"Faces Detected: {self.faces_detected}", (20, 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (100, 255, 100), 2)

    def _generate_fallback_frame(self):
        """Generates an animated test frame if physical camera is unavailable."""
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (25, 25, 30)
        
        # Draw cyber grid
        for x in range(0, 640, 40):
            cv2.line(frame, (x, 0), (x, 480), (35, 35, 45), 1)
        for y in range(0, 480, 40):
            cv2.line(frame, (0, y), (640, y), (35, 35, 45), 1)

        # Notice text
        cv2.putText(frame, "CAM STANDBY / SIMULATION MODE", (110, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 200, 255), 2)
        cv2.putText(frame, "Connect webcam to activate real-time feed", (115, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 170), 1)
        
        self.current_gesture = "Standby"
        self.faces_detected = 0
        ret, buffer = cv2.imencode('.jpg', frame)
        return buffer.tobytes()

    def process_frame(self):
        if not self.is_camera_open:
            self.cap.open(self.camera_index)
            self.is_camera_open = self.cap.isOpened()
            if not self.is_camera_open:
                time.sleep(0.05)
                return self._generate_fallback_frame()

        success, frame = self.cap.read()
        if not success:
            return self._generate_fallback_frame()

        # Flip horizontally for selfie mirror view
        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        self.current_gesture = "None"
        self.faces_detected = 0

        # Calculate FPS
        curr_time = time.time()
        time_diff = curr_time - self.prev_time
        if time_diff > 0:
            self.fps = 1.0 / time_diff
        self.prev_time = curr_time

        # 1. Face Detection Pipeline
        if self.mode in ('all', 'face_only'):
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces = self.face_cascade.detectMultiScale(
                gray,
                scaleFactor=1.2,
                minNeighbors=5,
                minSize=(60, 60)
            )
            self.faces_detected = len(faces)
            for (x, y, fw, fh) in faces:
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 128), 2)
                cv2.rectangle(frame, (x, y - 24), (x + 120, y), (0, 255, 128), -1)
                cv2.putText(frame, "ID: Verified", (x + 6, y - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)

        # 2. Hand Gesture Pipeline (MediaPipe GestureRecognizer)
        if self.mode in ('all', 'gesture_only'):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            result = self.gesture_recognizer.recognize(mp_image)

            if result.gestures and len(result.gestures) > 0:
                top_gesture = result.gestures[0][0]
                gesture_name = top_gesture.category_name
                
                # Friendly display names
                display_map = {
                    "Victory": "Peace (V Sign)",
                    "Pointing_Up": "Pointing",
                    "Open_Palm": "Open Palm",
                    "Closed_Fist": "Fist",
                    "Thumb_Up": "Thumbs Up",
                    "Thumb_Down": "Thumbs Down"
                }
                self.current_gesture = display_map.get(gesture_name, gesture_name)
                
                if self.current_gesture not in ("None", "Unrecognized"):
                    self._trigger_action(self.current_gesture)

            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                for hand_lms in result.hand_landmarks:
                    self._draw_hand_landmarks(frame, hand_lms)

        # Draw HUD overlay
        self._draw_hud(frame)

        # Compress to JPEG
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buffer.tobytes()

    def set_mode(self, new_mode):
        if new_mode in ['all', 'gesture_only', 'face_only']:
            self.mode = new_mode

    def toggle_actions(self, enabled):
        self.actions_enabled = enabled

    def release(self):
        if self.cap and self.is_camera_open:
            self.cap.release()
