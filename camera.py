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

        base_dir = os.path.dirname(__file__)

        # 1. MediaPipe Tasks GestureRecognizer Setup
        gesture_model_path = os.path.join(base_dir, 'gesture_recognizer.task')
        gesture_options = vision.GestureRecognizerOptions(
            base_options=python.BaseOptions(model_asset_path=gesture_model_path),
            num_hands=1,
            min_hand_detection_confidence=0.6,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=0.6
        )
        self.gesture_recognizer = vision.GestureRecognizer.create_from_options(gesture_options)

        # 2. MediaPipe Tasks FaceLandmarker Setup (for 52 ARKit Blendshapes & Emotion AI)
        face_model_path = os.path.join(base_dir, 'face_landmarker.task')
        self.has_face_landmarker = False
        if os.path.exists(face_model_path):
            try:
                face_options = vision.FaceLandmarkerOptions(
                    base_options=python.BaseOptions(model_asset_path=face_model_path),
                    output_face_blendshapes=True,
                    num_faces=1,
                    min_face_detection_confidence=0.5,
                    min_tracking_confidence=0.5
                )
                self.face_landmarker = vision.FaceLandmarker.create_from_options(face_options)
                self.has_face_landmarker = True
                logger.info("MediaPipe FaceLandmarker with Emotion Blendshapes loaded.")
            except Exception as e:
                logger.warning(f"Could not initialize FaceLandmarker: {e}")

        # 3. OpenCV Haar Cascade Fallback Setup (Face & Smile)
        cascade_path = os.path.join(base_dir, 'haarcascade_frontalface_default.xml')
        if not os.path.exists(cascade_path):
            cascade_path = getattr(cv2.data, 'haarcascades', '') + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        smile_path = os.path.join(base_dir, 'haarcascade_smile.xml')
        self.smile_cascade = cv2.CascadeClassifier(smile_path) if os.path.exists(smile_path) else None

        # Telemetry State
        self.current_gesture = "None"
        self.faces_detected = 0
        self.fps = 0.0
        self.prev_time = time.time()
        self.frame_count = 0
        
        # Action debouncing and controls
        self.last_action_time = 0
        self.action_cooldown = 1.3  # seconds
        self.actions_enabled = True
        self.mode = 'drawing'  # 'drawing', 'all', 'emotion', 'gesture_only', 'face_only'

        # ==========================================
        # 🎭 FACIAL EMOTION AI RECOGNITION STATE
        # ==========================================
        self.current_emotion = "Neutral 😐"
        self.emotion_confidence = 0.85
        self.smile_percentage = 0
        self.emotion_color = (220, 230, 240)
        
        # Exponential smoothing weights for stable, jitter-free emotions
        self.emotion_scores = {
            'happy': 0.0,
            'surprised': 0.0,
            'angry': 0.0,
            'sad': 0.0,
            'disgusted': 0.0,
            'winking': 0.0,
            'neutral': 0.5
        }

        # Emotion color map (BGR)
        self.emotion_color_map = {
            'Happy 😄': (50, 255, 120),       # Emerald
            'Surprised 😲': (0, 235, 255),    # Vibrant Yellow
            'Angry 😠': (50, 50, 255),        # Crimson Red
            'Sad 😢': (255, 200, 30),         # Ice Cyan
            'Disgusted 🤢': (200, 60, 220),   # Purple
            'Winking 😉': (210, 60, 255),     # Neon Pink
            'Neutral 😐': (220, 230, 240)     # Clean Mint White
        }

        # ==========================================
        # 🎨 AIR CANVAS / AIR DRAWING SYSTEM STATE
        # ==========================================
        self.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        self.prev_x = 0
        self.prev_y = 0
        self.drawing_state = "Standby"  # "Drawing", "Hover / Select", "Fist Eraser", "Standby"
        
        # Color palette mapping (BGR)
        self.colors = {
            "cyan": (255, 210, 30),     # Vibrant Neon Cyan
            "green": (50, 255, 120),    # Neon Emerald Green
            "pink": (210, 60, 255),     # Neon Pink
            "yellow": (0, 235, 255),    # Vibrant Yellow
            "red": (60, 60, 255),       # Electric Red
            "white": (255, 255, 255),   # Pure White
            "eraser": (0, 0, 0)         # Eraser mode
        }
        self.current_color_name = "cyan"
        self.current_color = self.colors["cyan"]
        self.brush_size = 6
        self.eraser_size = 35
        self.blackboard_mode = False

        # On-screen floating touch palette buttons (x1, y1, x2, y2)
        self.palette_buttons = [
            {"name": "cyan", "label": "CYAN", "rect": (15, 8, 92, 48), "color": (255, 210, 30)},
            {"name": "green", "label": "GREEN", "rect": (102, 8, 182, 48), "color": (50, 255, 120)},
            {"name": "pink", "label": "PINK", "rect": (192, 8, 270, 48), "color": (210, 60, 255)},
            {"name": "yellow", "label": "YELLOW", "rect": (280, 8, 360, 48), "color": (0, 235, 255)},
            {"name": "red", "label": "RED", "rect": (370, 8, 445, 48), "color": (60, 60, 255)},
            {"name": "eraser", "label": "ERASE", "rect": (455, 8, 535, 48), "color": (70, 75, 90)},
            {"name": "clear", "label": "CLEAR", "rect": (545, 8, 625, 48), "color": (40, 40, 200)}
        ]

    # ==========================================
    # 🎭 EMOTION AI PROCESSING
    # ==========================================
    def _process_emotions_from_blendshapes(self, blendshapes):
        """Classifies high-fidelity emotions from MediaPipe 52 ARKit blendshape coefficients."""
        if not blendshapes:
            return "Neutral 😐", 0.5, 0

        scores = {b.category_name: b.score for b in blendshapes}
        
        raw_smile = (scores.get('mouthSmileLeft', 0) + scores.get('mouthSmileRight', 0)) / 2.0
        jaw_open = scores.get('jawOpen', 0)
        brow_up = scores.get('browInnerUp', 0)
        brow_down = (scores.get('browDownLeft', 0) + scores.get('browDownRight', 0)) / 2.0
        frown = (scores.get('mouthFrownLeft', 0) + scores.get('mouthFrownRight', 0)) / 2.0
        sneer = (scores.get('noseSneerLeft', 0) + scores.get('noseSneerRight', 0)) / 2.0
        eye_blink_l = scores.get('eyeBlinkLeft', 0)
        eye_blink_r = scores.get('eyeBlinkRight', 0)

        # Raw scores dictionary
        current_raw = {
            'happy': raw_smile,
            'surprised': (jaw_open * 0.6 + brow_up * 0.4) if (jaw_open > 0.25 and brow_up > 0.2) else 0.0,
            'angry': brow_down if (brow_down > 0.25 and raw_smile < 0.2) else 0.0,
            'sad': frown if (frown > 0.20 and brow_up > 0.15 and raw_smile < 0.15) else 0.0,
            'disgusted': sneer if sneer > 0.30 else 0.0,
            'winking': 0.85 if ((eye_blink_l > 0.65 and eye_blink_r < 0.25) or (eye_blink_r > 0.65 and eye_blink_l < 0.25)) else 0.0,
            'neutral': max(0.0, 1.0 - (raw_smile * 1.5 + jaw_open + brow_down + frown))
        }

        # Apply exponential smoothing (alpha = 0.60 for instant responsiveness with no flicker)
        for k in self.emotion_scores:
            self.emotion_scores[k] = 0.60 * current_raw.get(k, 0.0) + 0.40 * self.emotion_scores[k]

        s = self.emotion_scores
        self.smile_percentage = int(min(1.0, s['happy'] * 1.6) * 100)

        # Determine winning emotion
        if s['winking'] > 0.55:
            emotion = 'Winking 😉'
            conf = s['winking']
        elif s['happy'] > 0.35:
            emotion = 'Happy 😄'
            conf = min(0.99, s['happy'] * 1.35)
        elif s['surprised'] > 0.30:
            emotion = 'Surprised 😲'
            conf = min(0.99, s['surprised'] * 1.4)
        elif s['angry'] > 0.32:
            emotion = 'Angry 😠'
            conf = min(0.99, s['angry'] * 1.4)
        elif s['sad'] > 0.28:
            emotion = 'Sad 😢'
            conf = min(0.99, s['sad'] * 1.4)
        elif s['disgusted'] > 0.32:
            emotion = 'Disgusted 🤢'
            conf = min(0.99, s['disgusted'] * 1.4)
        else:
            emotion = 'Neutral 😐'
            conf = max(0.55, min(0.95, s['neutral']))

        return emotion, conf, self.smile_percentage

    # ==========================================
    # AIR CANVAS METHODS
    # ==========================================
    def set_color(self, color_name):
        """Sets active drawing color or eraser."""
        if color_name in self.colors:
            self.current_color_name = color_name
            self.current_color = self.colors[color_name]
            logger.info(f"Air Canvas color set to: {color_name}")

    def set_brush_size(self, size):
        """Sets brush thickness."""
        self.brush_size = max(2, min(size, 40))

    def clear_canvas(self):
        """Wipes virtual canvas clean."""
        self.canvas[:] = 0
        self.prev_x, self.prev_y = 0, 0
        logger.info("Air Canvas cleared.")

    def toggle_blackboard(self, enabled=None):
        """Toggles between camera overlay mode and dark blackboard mode."""
        if enabled is not None:
            self.blackboard_mode = enabled
        else:
            self.blackboard_mode = not self.blackboard_mode
        return self.blackboard_mode

    def get_canvas_image(self):
        """Returns PNG encoded bytes of canvas for download."""
        bg = np.zeros_like(self.canvas)
        bg[:] = (20, 24, 33)
        gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 10, 255, cv2.THRESH_BINARY)
        mask_inv = cv2.bitwise_not(mask)
        bg_part = cv2.bitwise_and(bg, bg, mask=mask_inv)
        fg_part = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
        final_img = cv2.add(bg_part, fg_part)
        ret, buf = cv2.imencode('.png', final_img)
        return buf.tobytes() if ret else None

    def _draw_palette_header(self, frame):
        """Renders floating virtual palette buttons at the top of the video feed."""
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (640, 56), (15, 18, 26), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.line(frame, (0, 56), (640, 56), (45, 55, 75), 1)

        for btn in self.palette_buttons:
            x1, y1, x2, y2 = btn["rect"]
            is_active = (btn["name"] == self.current_color_name)
            
            if is_active:
                cv2.rectangle(frame, (x1, y1), (x2, y2), btn["color"], -1)
                cv2.rectangle(frame, (x1 - 2, y1 - 2), (x2 + 2, y2 + 2), (255, 255, 255), 2)
                text_col = (0, 0, 0) if btn["name"] in ("yellow", "cyan", "green", "pink") else (255, 255, 255)
            else:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (24, 30, 42), -1)
                cv2.rectangle(frame, (x1, y1), (x2, y2), btn["color"], 2)
                text_col = (220, 230, 240)

            font_scale = 0.40
            thickness = 2 if is_active else 1
            cv2.putText(frame, btn["label"], (x1 + 8, y1 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_col, thickness)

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
        if not self.actions_enabled or self.mode in ('drawing', 'emotion'):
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
        # Bottom-left telemetry banner
        cv2.rectangle(frame, (10, 360), (310, 472), (20, 24, 34), -1)
        cv2.rectangle(frame, (10, 360), (310, 472), (50, 60, 80), 1)

        # Status text
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 385),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 200), 2)
        cv2.putText(frame, f"Mode: {self.mode.upper()}", (20, 407),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 2)
        
        # Display emotion
        em_color = self.emotion_color_map.get(self.current_emotion, (220, 230, 240))
        cv2.putText(frame, f"Emotion: {self.current_emotion}", (20, 430),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, em_color, 2)
        
        if self.mode in ('drawing', 'all'):
            cv2.putText(frame, f"Pen: {self.drawing_state}", (20, 455),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 100), 2)
        else:
            cv2.putText(frame, f"Gesture: {self.current_gesture}", (20, 455),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 255, 100), 2)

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
        cv2.putText(frame, "CAM STANDBY / EMOTION & CANVAS SIMULATION", (60, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 200, 255), 2)
        cv2.putText(frame, "Connect webcam to experience Face Emotion & Air Drawing", (80, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 170), 1)
        
        self.current_gesture = "Standby"
        self.faces_detected = 0
        self.current_emotion = "Neutral 😐"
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
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self.frame_count += 1

        # Calculate FPS
        curr_time = time.time()
        time_diff = curr_time - self.prev_time
        if time_diff > 0:
            self.fps = 1.0 / time_diff
        self.prev_time = curr_time

        # =========================================================
        # 1. FACE EMOTION AI PIPELINE
        # =========================================================
        face_processed = False
        if self.mode in ('all', 'emotion', 'face_only') or (self.mode == 'drawing' and self.frame_count % 2 == 0):
            if self.has_face_landmarker:
                face_result = self.face_landmarker.detect(mp_image)
                if face_result.face_landmarks and len(face_result.face_landmarks) > 0:
                    face_processed = True
                    self.faces_detected = len(face_result.face_landmarks)
                    face_lms = face_result.face_landmarks[0]

                    # Extract blendshapes & classify emotion
                    if face_result.face_blendshapes and len(face_result.face_blendshapes) > 0:
                        blendshapes = face_result.face_blendshapes[0]
                        self.current_emotion, self.emotion_confidence, self.smile_percentage = \
                            self._process_emotions_from_blendshapes(blendshapes)
                    
                    # Compute face bounding box from 478 landmarks
                    xs = [lm.x * w for lm in face_lms]
                    ys = [lm.y * h for lm in face_lms]
                    bx1, bx2 = int(min(xs)), int(max(xs))
                    by1, by2 = int(min(ys)), int(max(ys))
                    
                    # Add breathing room
                    pad_x = int((bx2 - bx1) * 0.12)
                    pad_y = int((by2 - by1) * 0.15)
                    fx1, fx2 = max(0, bx1 - pad_x), min(w, bx2 + pad_x)
                    fy1, fy2 = max(0, by1 - pad_y), min(h, by2 + pad_y)

                    # Dynamic color based on emotion
                    em_color = self.emotion_color_map.get(self.current_emotion, (220, 230, 240))
                    
                    # Draw cyber bounding box
                    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), em_color, 2)
                    
                    # Corner brackets for HUD feel
                    corner_len = 16
                    cv2.line(frame, (fx1, fy1), (fx1 + corner_len, fy1), (255, 255, 255), 3)
                    cv2.line(frame, (fx1, fy1), (fx1, fy1 + corner_len), (255, 255, 255), 3)
                    cv2.line(frame, (fx2, fy1), (fx2 - corner_len, fy1), (255, 255, 255), 3)
                    cv2.line(frame, (fx2, fy1), (fx2, fy1 + corner_len), (255, 255, 255), 3)
                    cv2.line(frame, (fx1, fy2), (fx1 + corner_len, fy2), (255, 255, 255), 3)
                    cv2.line(frame, (fx1, fy2), (fx1, fy2 - corner_len), (255, 255, 255), 3)
                    cv2.line(frame, (fx2, fy2), (fx2 - corner_len, fy2), (255, 255, 255), 3)
                    cv2.line(frame, (fx2, fy2), (fx2, fy2 - corner_len), (255, 255, 255), 3)

                    # Badge above face showing emotion & confidence
                    tag_w = 210
                    tag_h = 26
                    tag_y1 = max(58, fy1 - tag_h - 4)
                    cv2.rectangle(frame, (fx1, tag_y1), (fx1 + tag_w, tag_y1 + tag_h), (20, 24, 34), -1)
                    cv2.rectangle(frame, (fx1, tag_y1), (fx1 + tag_w, tag_y1 + tag_h), em_color, 1)
                    conf_pct = int(self.emotion_confidence * 100)
                    cv2.putText(frame, f"{self.current_emotion} ({conf_pct}%)", (fx1 + 8, tag_y1 + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, em_color, 2)
                else:
                    self.faces_detected = 0

            # Fallback to OpenCV Haar Cascade if MediaPipe Landmarker did not detect
            if not face_processed:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
                self.faces_detected = len(faces)
                for (x, y, fw, fh) in faces:
                    em_text = "Neutral 😐"
                    em_col = (220, 230, 240)
                    if self.smile_cascade is not None:
                        roi_gray = gray[y:y+fh, x:x+fw]
                        smiles = self.smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.7, minNeighbors=22)
                        if len(smiles) > 0:
                            em_text = "Happy 😄"
                            em_col = (50, 255, 120)
                            self.smile_percentage = 80
                    self.current_emotion = em_text
                    cv2.rectangle(frame, (x, y), (x + fw, y + fh), em_col, 2)
                    cv2.putText(frame, em_text, (x + 6, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, em_col, 2)

        # =========================================================
        # 2. HAND GESTURE & AIR DRAWING PIPELINE
        # =========================================================
        hand_detected = False
        if self.mode in ('all', 'drawing', 'gesture_only'):
            result = self.gesture_recognizer.recognize(mp_image)

            # Classify general gesture
            if result.gestures and len(result.gestures) > 0:
                top_gesture = result.gestures[0][0]
                gesture_name = top_gesture.category_name
                display_map = {
                    "Victory": "Peace (V Sign)",
                    "Pointing_Up": "Pointing",
                    "Open_Palm": "Open Palm",
                    "Closed_Fist": "Fist",
                    "Thumb_Up": "Thumbs Up",
                    "Thumb_Down": "Thumbs Down"
                }
                self.current_gesture = display_map.get(gesture_name, gesture_name)
                
                # Only trigger desktop actions when not in pure drawing or emotion mode
                if self.mode not in ('drawing', 'emotion') and self.current_gesture not in ("None", "Unrecognized"):
                    self._trigger_action(self.current_gesture)

            # Process 21 hand landmarks for Air Drawing
            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                hand_detected = True
                hand_lms = result.hand_landmarks[0]
                
                if not self.blackboard_mode:
                    self._draw_hand_landmarks(frame, hand_lms)

                # Extract key finger tip and PIP coordinates
                lms = hand_lms
                ix, iy = int(lms[8].x * w), int(lms[8].y * h)
                mx, my = int(lms[12].x * w), int(lms[12].y * h)
                
                index_up = lms[8].y < lms[6].y
                middle_up = lms[12].y < lms[10].y
                ring_up = lms[16].y < lms[14].y
                pinky_up = lms[20].y < lms[18].y

                if self.mode in ('drawing', 'all'):
                    # --- STATE 1: HOVER / SELECTION (Index + Middle Up) ---
                    if index_up and middle_up and not ring_up:
                        self.drawing_state = "Hover / Select"
                        self.prev_x, self.prev_y = 0, 0
                        
                        cx, cy = (ix + mx) // 2, (iy + my) // 2
                        cv2.circle(frame, (cx, cy), 18, (255, 255, 255), 2)
                        cv2.circle(frame, (cx, cy), 8, self.current_color, -1)

                        # Virtual Palette interaction when finger is at top header
                        if cy < 56:
                            for btn in self.palette_buttons:
                                bx1, by1, bx2, by2 = btn["rect"]
                                if bx1 <= cx <= bx2 and by1 <= cy <= by2:
                                    if btn["name"] == "clear":
                                        self.clear_canvas()
                                        cv2.putText(frame, "CANVAS CLEARED!", (220, 240),
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 0, 255), 2)
                                    else:
                                        self.set_color(btn["name"])
                                    break

                    # --- STATE 2: AIR DRAWING (Only Index Finger Extended) ---
                    elif index_up and not middle_up and not ring_up and not pinky_up:
                        if iy > 56:
                            self.drawing_state = "Drawing ✍️"
                            
                            if self.prev_x == 0 and self.prev_y == 0:
                                self.prev_x, self.prev_y = ix, iy

                            smooth_x = int(0.65 * ix + 0.35 * self.prev_x)
                            smooth_y = int(0.65 * iy + 0.35 * self.prev_y)

                            if self.current_color_name == "eraser":
                                cv2.circle(self.canvas, (smooth_x, smooth_y), self.eraser_size, (0, 0, 0), -1)
                                cv2.circle(frame, (smooth_x, smooth_y), self.eraser_size, (220, 220, 255), 2)
                            else:
                                cv2.line(self.canvas, (self.prev_x, self.prev_y), (smooth_x, smooth_y),
                                         self.current_color, self.brush_size)
                                cv2.circle(self.canvas, (smooth_x, smooth_y), self.brush_size // 2,
                                           self.current_color, -1)
                                
                                # Stylus cursor
                                cv2.circle(frame, (smooth_x, smooth_y), self.brush_size + 4, self.current_color, 2)
                                cv2.circle(frame, (smooth_x, smooth_y), 4, (255, 255, 255), -1)

                            self.prev_x, self.prev_y = smooth_x, smooth_y
                        else:
                            self.prev_x, self.prev_y = 0, 0
                            self.drawing_state = "Hover / Select"

                    # --- STATE 3: FIST ERASER (All fingers folded) ---
                    elif not index_up and not middle_up and not ring_up and not pinky_up:
                        self.drawing_state = "Fist Eraser 🧹"
                        self.prev_x, self.prev_y = 0, 0
                        wrist_x, wrist_y = int(lms[0].x * w), int(lms[0].y * h)
                        cv2.circle(self.canvas, (wrist_x, wrist_y), 45, (0, 0, 0), -1)
                        cv2.circle(frame, (wrist_x, wrist_y), 45, (100, 100, 240), 2)
                        cv2.putText(frame, "RUBBING", (wrist_x - 35, wrist_y - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 255), 2)

                    # --- STATE 4: OPEN PALM (Hover / Waving) ---
                    elif all([index_up, middle_up, ring_up, pinky_up]):
                        self.drawing_state = "Open Palm (Hover)"
                        self.prev_x, self.prev_y = 0, 0
                    else:
                        self.drawing_state = "Hover"
                        self.prev_x, self.prev_y = 0, 0

        if not hand_detected:
            self.prev_x, self.prev_y = 0, 0
            self.drawing_state = "Standby"

        # 3. Canvas Merging & Overlay
        if self.mode in ('drawing', 'all'):
            canvas_gray = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            _, mask = cv2.threshold(canvas_gray, 10, 255, cv2.THRESH_BINARY)
            mask_inv = cv2.bitwise_not(mask)

            if self.blackboard_mode:
                slate = np.zeros_like(frame)
                slate[:] = (22, 26, 35)
                slate_bg = cv2.bitwise_and(slate, slate, mask=mask_inv)
                canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
                frame = cv2.add(slate_bg, canvas_fg)
            else:
                frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
                canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
                frame = cv2.add(frame_bg, canvas_fg)

            self._draw_palette_header(frame)

        # Draw Telemetry HUD
        self._draw_hud(frame)

        # Compress to JPEG
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buffer.tobytes()

    def set_mode(self, new_mode):
        if new_mode in ['drawing', 'all', 'emotion', 'gesture_only', 'face_only']:
            self.mode = new_mode
            self.prev_x, self.prev_y = 0, 0
            logger.info(f"System mode switched to: {new_mode}")

    def toggle_actions(self, enabled):
        self.actions_enabled = enabled

    def release(self):
        if self.cap and self.is_camera_open:
            self.cap.release()
