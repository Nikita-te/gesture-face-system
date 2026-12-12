import cv2
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
import numpy as np
import time
import math
import os
import logging
import threading
from collections import deque

from os_controller import OSController

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VisionSystem")

# Standard 21-point Hand Landmark Connections
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (9, 10), (10, 11), (11, 12),           # Middle
    (13, 14), (14, 15), (15, 16),          # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17), (0, 9), (0, 13) # Palm
]

GESTURE_PROFILES = {
    "os_media": {
        "label": "OS & Media Control",
        "mappings": [
            {"gesture": "👍 Thumbs Up", "action": "Volume Up (+5%)"},
            {"gesture": "👎 Thumbs Down", "action": "Volume Down (-5%)"},
            {"gesture": "🖐️ Open Palm (Hold)", "action": "Play / Pause Media"},
            {"gesture": "✊ Closed Fist (Hold)", "action": "Mute / Unmute Audio"},
            {"gesture": "☝️ Index Up", "action": "Scroll Up"},
            {"gesture": "✌️ Peace Sign", "action": "Scroll Down"},
            {"gesture": "3️⃣ Three Fingers (Hold)", "action": "Take Screenshot"},
            {"gesture": "🤟 Rock / Love (Hold)", "action": "Open Browser URL"},
            {"gesture": "👋 Swipe Left / Right", "action": "Prev / Next Track"},
        ],
    },
    "presentation": {
        "label": "Presentation & Slides",
        "mappings": [
            {"gesture": "👋 Swipe Right / 👍", "action": "Next Slide / Page"},
            {"gesture": "👋 Swipe Left / 👎", "action": "Previous Slide / Page"},
            {"gesture": "☝️ Index Up", "action": "Scroll Up"},
            {"gesture": "✌️ Peace Sign", "action": "Scroll Down"},
            {"gesture": "🖐️ Open Palm (Hold)", "action": "Play / Pause (Space)"},
            {"gesture": "3️⃣ Three Fingers (Hold)", "action": "Take Screenshot"},
            {"gesture": "🤟 Rock / Love (Hold)", "action": "Switch Window (Alt+Tab)"},
        ],
    },
    "browser": {
        "label": "Browser & Reading",
        "mappings": [
            {"gesture": "👋 Swipe Right / 👍", "action": "Next Browser Tab"},
            {"gesture": "👋 Swipe Left / 👎", "action": "Previous Browser Tab"},
            {"gesture": "☝️ Index Up", "action": "Scroll Up"},
            {"gesture": "✌️ Peace Sign", "action": "Scroll Down"},
            {"gesture": "🖐️ Open Palm (Hold)", "action": "Zoom In (Ctrl +)"},
            {"gesture": "✊ Closed Fist (Hold)", "action": "Zoom Out (Ctrl -)"},
            {"gesture": "3️⃣ Three Fingers (Hold)", "action": "Take Screenshot"},
            {"gesture": "🤟 Rock / Love (Hold)", "action": "Open Custom URL"},
        ],
    },
}


class VisionSystem:
    def __init__(self, camera_source=None):
        default_source = os.environ.get("CAMERA_SOURCE", "http://192.168.31.211:8080/video")
        self.cam_lock = threading.Lock()
        self.camera_source = self._normalize_camera_source(
            default_source if camera_source is None else camera_source
        )
        self.cap = None
        self.is_camera_open = False
        self._open_camera()

        base_dir = os.path.dirname(__file__)

        # OS Automation Engine (X11 XTEST + pactl/wpctl + screenshot)
        self.os_ctrl = OSController(screenshot_dir=os.path.join(base_dir, "screenshots"))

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

        # 2. MediaPipe Tasks FaceLandmarker Setup (52 ARKit Blendshapes & Emotion AI)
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

        # Mode & Gesture Task Controls
        # Modes: 'drawing', 'gesture_only', 'air_mouse', 'emotion', 'all', 'face_only'
        self.mode = 'drawing'
        self.gesture_profile = 'os_media'  # 'os_media', 'presentation', 'browser'
        self.actions_enabled = True
        self.custom_url = "https://github.com"

        # Hold-to-confirm & Debounce State
        self.hold_gesture = None
        self.hold_start_time = 0.0
        self.hold_progress = 0.0
        self.hold_required_sec = 0.45
        self.hold_fired = False
        self.last_repeat_time = 0.0
        self.repeat_interval = 0.28

        # Swipe Detection Window: stores (timestamp, norm_x)
        self.palm_x_history = deque(maxlen=12)
        self.last_swipe_time = 0.0
        self.swipe_cooldown = 0.9

        # Action Feedback Toast & History
        self.last_action_toast = ""
        self.last_action_toast_time = 0.0
        self.action_history = deque(maxlen=8)
        self.last_screenshot = None

        # Cached System Audio Info (polled gently)
        self.system_volume = None
        self.system_muted = False
        self._last_vol_check = 0.0

        # Air Mouse State
        self.mouse_smooth_x = self.os_ctrl.screen_w // 2
        self.mouse_smooth_y = self.os_ctrl.screen_h // 2
        self.last_click_time = 0.0
        self.last_mouse_scroll_time = 0.0
        self.mouse_state_label = "Idle"

        # ==========================================
        # 🎭 FACIAL EMOTION AI RECOGNITION STATE
        # ==========================================
        self.current_emotion = "Neutral 😐"
        self.emotion_confidence = 0.85
        self.smile_percentage = 0
        self.emotion_color = (220, 230, 240)
        self.emotion_scores = {
            'happy': 0.0,
            'surprised': 0.0,
            'angry': 0.0,
            'sad': 0.0,
            'disgusted': 0.0,
            'winking': 0.0,
            'neutral': 0.5
        }
        self.emotion_color_map = {
            'Happy 😄': (50, 255, 120),
            'Surprised 😲': (0, 235, 255),
            'Angry 😠': (50, 50, 255),
            'Sad 😢': (255, 200, 30),
            'Disgusted 🤢': (200, 60, 220),
            'Winking 😉': (210, 60, 255),
            'Neutral 😐': (220, 230, 240)
        }

        # ==========================================
        # 🎨 AIR CANVAS / AIR DRAWING SYSTEM STATE
        # ==========================================
        self.canvas = np.zeros((480, 640, 3), dtype=np.uint8)
        self.prev_x = 0
        self.prev_y = 0
        self.drawing_state = "Standby"
        self.colors = {
            "cyan": (255, 210, 30),
            "green": (50, 255, 120),
            "pink": (210, 60, 255),
            "yellow": (0, 235, 255),
            "red": (60, 60, 255),
            "white": (255, 255, 255),
            "eraser": (0, 0, 0)
        }
        self.current_color_name = "cyan"
        self.current_color = self.colors["cyan"]
        self.brush_size = 6
        self.eraser_size = 35
        self.blackboard_mode = False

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

        current_raw = {
            'happy': raw_smile,
            'surprised': (jaw_open * 0.6 + brow_up * 0.4) if (jaw_open > 0.25 and brow_up > 0.2) else 0.0,
            'angry': brow_down if (brow_down > 0.25 and raw_smile < 0.2) else 0.0,
            'sad': frown if (frown > 0.20 and brow_up > 0.15 and raw_smile < 0.15) else 0.0,
            'disgusted': sneer if sneer > 0.30 else 0.0,
            'winking': 0.85 if ((eye_blink_l > 0.65 and eye_blink_r < 0.25) or (eye_blink_r > 0.65 and eye_blink_l < 0.25)) else 0.0,
            'neutral': max(0.0, 1.0 - (raw_smile * 1.5 + jaw_open + brow_down + frown))
        }

        for k in self.emotion_scores:
            self.emotion_scores[k] = 0.60 * current_raw.get(k, 0.0) + 0.40 * self.emotion_scores[k]

        s = self.emotion_scores
        self.smile_percentage = int(min(1.0, s['happy'] * 1.6) * 100)

        if s['winking'] > 0.55:
            return 'Winking 😉', s['winking'], self.smile_percentage
        elif s['happy'] > 0.35:
            return 'Happy 😄', min(0.99, s['happy'] * 1.35), self.smile_percentage
        elif s['surprised'] > 0.30:
            return 'Surprised 😲', min(0.99, s['surprised'] * 1.4), self.smile_percentage
        elif s['angry'] > 0.32:
            return 'Angry 😠', min(0.99, s['angry'] * 1.4), self.smile_percentage
        elif s['sad'] > 0.28:
            return 'Sad 😢', min(0.99, s['sad'] * 1.4), self.smile_percentage
        elif s['disgusted'] > 0.32:
            return 'Disgusted 🤢', min(0.99, s['disgusted'] * 1.4), self.smile_percentage
        return 'Neutral 😐', max(0.55, min(0.95, s['neutral'])), self.smile_percentage

    # ==========================================
    # 🎮 IMPROVED GESTURE TASK ENGINE
    # ==========================================
    def _record_action(self, gesture_name, message):
        """Stores executed gesture task in toast + recent history."""
        if not message:
            return
        self.last_action_toast = message
        self.last_action_toast_time = time.time()
        self.action_history.appendleft({
            "time": time.strftime("%H:%M:%S"),
            "gesture": gesture_name,
            "action": message,
            "profile": self.gesture_profile if self.mode != "air_mouse" else "air_mouse"
        })
        logger.info(f"[{gesture_name}] -> {message}")

    def _classify_detailed_gesture(self, mp_gesture_name, lms):
        """
        Combines MediaPipe GestureRecognizer output with geometric 21-landmark rules
        for higher accuracy and extra gestures (Three Fingers, Pinch, Rock/Love).
        """
        index_up = lms[8].y < lms[6].y
        middle_up = lms[12].y < lms[10].y
        ring_up = lms[16].y < lms[14].y
        pinky_up = lms[20].y < lms[18].y

        # Thumb-Index Pinch distance (normalized 0..1)
        pinch_dist = math.hypot(lms[4].x - lms[8].x, lms[4].y - lms[8].y)
        if pinch_dist < 0.045 and not ring_up:
            return "Pinch"

        # 3-Finger sign (Index + Middle + Ring up, Pinky folded)
        if index_up and middle_up and ring_up and not pinky_up:
            return "Three Fingers"

        # Rock / I Love You (Index + Pinky up, Middle + Ring folded)
        if index_up and not middle_up and not ring_up and pinky_up:
            return "Rock / Love"

        display_map = {
            "Victory": "Peace (V Sign)",
            "Pointing_Up": "Pointing",
            "Open_Palm": "Open Palm",
            "Closed_Fist": "Fist",
            "Thumb_Up": "Thumbs Up",
            "Thumb_Down": "Thumbs Down",
            "ILoveYou": "Rock / Love",
        }
        mapped = display_map.get(mp_gesture_name)
        if mapped:
            return mapped

        # Geometric fallback if MediaPipe returns None/Unrecognized
        if index_up and not middle_up and not ring_up and not pinky_up:
            return "Pointing"
        if index_up and middle_up and not ring_up and not pinky_up:
            return "Peace (V Sign)"
        if all([index_up, middle_up, ring_up, pinky_up]):
            return "Open Palm"
        if not any([index_up, middle_up, ring_up, pinky_up]):
            return "Fist"
        return "None"

    def _detect_swipe(self, lms):
        """Detects quick horizontal hand wave (Swipe Left / Swipe Right)."""
        now = time.time()
        palm_x = lms[9].x  # Middle finger MCP = stable palm center
        self.palm_x_history.append((now, palm_x))

        if now - self.last_swipe_time < self.swipe_cooldown:
            return None

        # Compare against oldest point within last 0.35s
        recent = [(t, x) for (t, x) in self.palm_x_history if now - t <= 0.35]
        if len(recent) >= 4:
            dx = palm_x - recent[0][1]
            if dx > 0.22:
                self.last_swipe_time = now
                self.palm_x_history.clear()
                return "Swipe Right"
            elif dx < -0.22:
                self.last_swipe_time = now
                self.palm_x_history.clear()
                return "Swipe Left"
        return None

    def _execute_task_for_gesture(self, gesture_name, is_continuous=False):
        """Runs the OS task mapped to `gesture_name` under the active `gesture_profile`."""
        profile = self.gesture_profile
        msg = None

        if profile == "os_media":
            if gesture_name == "Thumbs Up":
                msg = self.os_ctrl.volume_up(5)
            elif gesture_name == "Thumbs Down":
                msg = self.os_ctrl.volume_down(5)
            elif gesture_name == "Pointing":
                self.os_ctrl.scroll(3)
                msg = "⬆️ Scroll Up"
            elif gesture_name == "Peace (V Sign)":
                self.os_ctrl.scroll(-3)
                msg = "⬇️ Scroll Down"
            elif gesture_name == "Open Palm":
                msg = self.os_ctrl.media_play_pause()
            elif gesture_name == "Fist":
                msg = self.os_ctrl.toggle_mute()
            elif gesture_name == "Three Fingers":
                msg, fname = self.os_ctrl.take_screenshot()
                if fname:
                    self.last_screenshot = fname
            elif gesture_name == "Rock / Love":
                msg = self.os_ctrl.open_url(self.custom_url)
            elif gesture_name == "Swipe Right":
                msg = self.os_ctrl.media_next()
            elif gesture_name == "Swipe Left":
                msg = self.os_ctrl.media_prev()

        elif profile == "presentation":
            if gesture_name in ("Swipe Right", "Thumbs Up"):
                msg = self.os_ctrl.next_slide()
            elif gesture_name in ("Swipe Left", "Thumbs Down"):
                msg = self.os_ctrl.prev_slide()
            elif gesture_name == "Pointing":
                self.os_ctrl.scroll(3)
                msg = "⬆️ Scroll Up"
            elif gesture_name == "Peace (V Sign)":
                self.os_ctrl.scroll(-3)
                msg = "⬇️ Scroll Down"
            elif gesture_name == "Open Palm":
                self.os_ctrl.press_key("space")
                msg = "⏯️ Slide / Media Pause"
            elif gesture_name == "Three Fingers":
                msg, fname = self.os_ctrl.take_screenshot()
                if fname:
                    self.last_screenshot = fname
            elif gesture_name == "Rock / Love":
                msg = self.os_ctrl.switch_window()

        elif profile == "browser":
            if gesture_name in ("Swipe Right", "Thumbs Up"):
                msg = self.os_ctrl.next_tab()
            elif gesture_name in ("Swipe Left", "Thumbs Down"):
                msg = self.os_ctrl.prev_tab()
            elif gesture_name == "Pointing":
                self.os_ctrl.scroll(3)
                msg = "⬆️ Scroll Up"
            elif gesture_name == "Peace (V Sign)":
                self.os_ctrl.scroll(-3)
                msg = "⬇️ Scroll Down"
            elif gesture_name == "Open Palm":
                msg = self.os_ctrl.zoom_in()
            elif gesture_name == "Fist":
                msg = self.os_ctrl.zoom_out()
            elif gesture_name == "Three Fingers":
                msg, fname = self.os_ctrl.take_screenshot()
                if fname:
                    self.last_screenshot = fname
            elif gesture_name == "Rock / Love":
                msg = self.os_ctrl.open_url(self.custom_url)

        if msg:
            self._record_action(gesture_name, msg)

    def _handle_gesture_tasks(self, frame, gesture_name, lms):
        """Handles hold-to-confirm discrete tasks, smooth repeat tasks, and swipes."""
        if not self.actions_enabled:
            self.hold_progress = 0.0
            return

        now = time.time()
        h, w, _ = frame.shape
        palm_cx, palm_cy = int(lms[9].x * w), int(lms[9].y * h)

        # 1. Instant Swipe Detection
        swipe = self._detect_swipe(lms)
        if swipe:
            self.current_gesture = swipe
            self._execute_task_for_gesture(swipe)
            self.hold_gesture = None
            self.hold_progress = 0.0
            return

        # 2. Continuous / Repeat Gestures (Volume & Scroll)
        continuous_set = {"Thumbs Up", "Thumbs Down", "Pointing", "Peace (V Sign)"}
        if gesture_name in continuous_set:
            self.hold_gesture = None
            self.hold_progress = 0.0
            if now - self.last_repeat_time >= self.repeat_interval:
                self.last_repeat_time = now
                self._execute_task_for_gesture(gesture_name, is_continuous=True)
            return

        # 3. Hold-to-Confirm Discrete Gestures (Screenshot, Mute, Play/Pause, Browser, Alt+Tab)
        discrete_set = {"Open Palm", "Fist", "Three Fingers", "Rock / Love"}
        if gesture_name in discrete_set:
            if self.hold_gesture != gesture_name:
                self.hold_gesture = gesture_name
                self.hold_start_time = now
                self.hold_fired = False

            elapsed = now - self.hold_start_time
            self.hold_progress = min(1.0, elapsed / self.hold_required_sec)

            # Draw sleek confirmation ring around palm center
            ring_color = (50, 255, 120) if self.hold_fired else (0, 220, 255)
            cv2.circle(frame, (palm_cx, palm_cy), 34, (40, 50, 65), 3)
            end_angle = int(360 * self.hold_progress)
            cv2.ellipse(frame, (palm_cx, palm_cy), (34, 34), -90, 0, end_angle, ring_color, 5)

            if self.hold_progress >= 1.0 and not self.hold_fired:
                self.hold_fired = True
                self._execute_task_for_gesture(gesture_name)
        else:
            self.hold_gesture = None
            self.hold_progress = 0.0
            self.hold_fired = False

    def _handle_air_mouse(self, frame, gesture_name, lms):
        """Touchless OS Cursor control via hand landmarks."""
        h, w, _ = frame.shape
        # Active tracking zone inside frame (provides comfortable margin for edges)
        pad_x1, pad_y1 = 90, 70
        pad_x2, pad_y2 = w - 90, h - 90
        cv2.rectangle(frame, (pad_x1, pad_y1), (pad_x2, pad_y2), (56, 189, 248), 1)
        cv2.putText(frame, "AIR MOUSE ZONE", (pad_x1 + 6, pad_y1 + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (56, 189, 248), 1)

        ix, iy = int(lms[8].x * w), int(lms[8].y * h)
        now = time.time()

        # Closed Fist -> Pause cursor
        if gesture_name == "Fist":
            self.mouse_state_label = "Paused (Fist)"
            cv2.circle(frame, (ix, iy), 14, (100, 100, 240), 2)
            return

        # Pinch -> Left Click
        if gesture_name == "Pinch":
            self.mouse_state_label = "Left Click 🤏"
            cv2.circle(frame, (ix, iy), 18, (50, 255, 120), -1)
            if now - self.last_click_time > 0.55 and self.actions_enabled:
                self.last_click_time = now
                self.os_ctrl.mouse_click(1)
                self._record_action("Pinch", "🖱️ Left Click")
            return

        # Three Fingers -> Right Click (hold 0.4s)
        if gesture_name == "Three Fingers":
            self.mouse_state_label = "Right Click Hold"
            if self.hold_gesture != "Three Fingers":
                self.hold_gesture = "Three Fingers"
                self.hold_start_time = now
                self.hold_fired = False
            elapsed = now - self.hold_start_time
            self.hold_progress = min(1.0, elapsed / 0.40)
            cv2.ellipse(frame, (ix, iy), (26, 26), -90, 0, int(360 * self.hold_progress), (210, 60, 255), 4)
            if self.hold_progress >= 1.0 and not self.hold_fired and self.actions_enabled:
                self.hold_fired = True
                self.os_ctrl.mouse_click(3)
                self._record_action("Three Fingers", "🖱️ Right Click")
            return
        else:
            self.hold_gesture = None
            self.hold_progress = 0.0

        # Peace (2 Fingers) -> Scroll Up/Down based on vertical position
        if gesture_name == "Peace (V Sign)":
            mid_y = (pad_y1 + pad_y2) // 2
            if iy < mid_y - 30:
                self.mouse_state_label = "Scrolling Up ⬆️"
                if now - self.last_mouse_scroll_time > 0.15 and self.actions_enabled:
                    self.last_mouse_scroll_time = now
                    self.os_ctrl.scroll(2)
            elif iy > mid_y + 30:
                self.mouse_state_label = "Scrolling Down ⬇️"
                if now - self.last_mouse_scroll_time > 0.15 and self.actions_enabled:
                    self.last_mouse_scroll_time = now
                    self.os_ctrl.scroll(-2)
            else:
                self.mouse_state_label = "Scroll Neutral"
            return

        # Index Finger Move -> Smooth Cursor Tracking
        self.mouse_state_label = "Moving Cursor 🖱️"
        norm_x = np.clip((ix - pad_x1) / float(pad_x2 - pad_x1), 0.0, 1.0)
        norm_y = np.clip((iy - pad_y1) / float(pad_y2 - pad_y1), 0.0, 1.0)

        target_x = norm_x * self.os_ctrl.screen_w
        target_y = norm_y * self.os_ctrl.screen_h

        # Exponential smoothing + deadzone
        dx = target_x - self.mouse_smooth_x
        dy = target_y - self.mouse_smooth_y
        if math.hypot(dx, dy) > 3.5:
            self.mouse_smooth_x += 0.35 * dx
            self.mouse_smooth_y += 0.35 * dy
            if self.actions_enabled:
                self.os_ctrl.move_mouse(self.mouse_smooth_x, self.mouse_smooth_y)

        cv2.circle(frame, (ix, iy), 10, (0, 235, 255), 2)
        cv2.circle(frame, (ix, iy), 4, (255, 255, 255), -1)

    # ==========================================
    # AIR CANVAS METHODS
    # ==========================================
    def set_color(self, color_name):
        if color_name in self.colors:
            self.current_color_name = color_name
            self.current_color = self.colors[color_name]
            logger.info(f"Air Canvas color set to: {color_name}")

    def set_brush_size(self, size):
        self.brush_size = max(2, min(size, 40))

    def clear_canvas(self):
        self.canvas[:] = 0
        self.prev_x, self.prev_y = 0, 0
        logger.info("Air Canvas cleared.")

    def toggle_blackboard(self, enabled=None):
        if enabled is not None:
            self.blackboard_mode = enabled
        else:
            self.blackboard_mode = not self.blackboard_mode
        return self.blackboard_mode

    def get_canvas_image(self):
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

            cv2.putText(frame, btn["label"], (x1 + 8, y1 + 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.40, text_col, 2 if is_active else 1)

    def _draw_hand_landmarks(self, frame, landmarks):
        h, w, _ = frame.shape
        points = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
        for start_idx, end_idx in HAND_CONNECTIONS:
            if start_idx < len(points) and end_idx < len(points):
                cv2.line(frame, points[start_idx], points[end_idx], (0, 230, 255), 2)
        for pt in points:
            cv2.circle(frame, pt, 4, (0, 255, 128), -1)
            cv2.circle(frame, pt, 2, (255, 255, 255), -1)

    def _draw_action_toast(self, frame):
        """Draws a floating action toast banner at the top-center when a gesture fires."""
        if not self.last_action_toast:
            return
        if time.time() - self.last_action_toast_time > 2.2:
            return
        # Strip non-ASCII emojis for OpenCV bitmap font readability
        ascii_msg = self.last_action_toast.encode('ascii', 'ignore').decode('ascii').strip()
        if not ascii_msg:
            ascii_msg = "Action Executed"
        y_top = 64 if self.mode in ('drawing', 'all') else 14
        cv2.rectangle(frame, (170, y_top), (470, y_top + 32), (16, 24, 38), -1)
        cv2.rectangle(frame, (170, y_top), (470, y_top + 32), (50, 255, 120), 2)
        cv2.putText(frame, ascii_msg[:30], (182, y_top + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (50, 255, 120), 2)

    def _draw_hud(self, frame):
        """Draws a sleek overlay HUD with telemetry on the video frame."""
        cv2.rectangle(frame, (10, 360), (315, 472), (20, 24, 34), -1)
        cv2.rectangle(frame, (10, 360), (315, 472), (50, 60, 80), 1)

        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 385),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 200), 2)
        cv2.putText(frame, f"Mode: {self.mode.upper()}", (20, 407),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 220, 255), 2)

        em_ascii = self.current_emotion.encode('ascii', 'ignore').decode('ascii').strip()
        em_color = self.emotion_color_map.get(self.current_emotion, (220, 230, 240))
        cv2.putText(frame, f"Emotion: {em_ascii}", (20, 430),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, em_color, 2)

        if self.mode in ('drawing', 'all'):
            pen_ascii = self.drawing_state.encode('ascii', 'ignore').decode('ascii').strip()
            cv2.putText(frame, f"Pen: {pen_ascii}", (20, 455),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 100), 2)
        elif self.mode == 'air_mouse':
            m_ascii = self.mouse_state_label.encode('ascii', 'ignore').decode('ascii').strip()
            cv2.putText(frame, f"Mouse: {m_ascii}", (20, 455),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 200, 100), 2)
        else:
            cv2.putText(frame, f"Gesture: {self.current_gesture}", (20, 455),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (100, 255, 100), 2)

    def _generate_fallback_frame(self):
        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[:] = (25, 25, 30)
        for x in range(0, 640, 40):
            cv2.line(frame, (x, 0), (x, 480), (35, 35, 45), 1)
        for y in range(0, 480, 40):
            cv2.line(frame, (0, y), (640, y), (35, 35, 45), 1)
        cv2.putText(frame, "CAM STANDBY / SIMULATION MODE", (110, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 200, 255), 2)
        cv2.putText(frame, "Connect webcam for live Gesture Tasks & Air Canvas", (90, 260),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (160, 160, 170), 1)
        self.current_gesture = "Standby"
        self.faces_detected = 0
        self.current_emotion = "Neutral 😐"
        ret, buffer = cv2.imencode('.jpg', frame)
        return buffer.tobytes()

    def process_frame(self):
        with self.cam_lock:
            if not self.is_camera_open or self.cap is None:
                self._open_camera_unlocked()
                if not self.is_camera_open:
                    time.sleep(0.05)
                    return self._generate_fallback_frame()

            success, frame = self.cap.read()
            if not success or frame is None:
                if self.cap is not None:
                    self.cap.release()
                    self.cap = None
                self.is_camera_open = False
                return self._generate_fallback_frame()

        if frame.shape[1] != 640 or frame.shape[0] != 480:
            frame = cv2.resize(frame, (640, 480), interpolation=cv2.INTER_AREA)

        frame = cv2.flip(frame, 1)
        h, w, _ = frame.shape
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        self.frame_count += 1

        curr_time = time.time()
        time_diff = curr_time - self.prev_time
        if time_diff > 0:
            self.fps = 1.0 / time_diff
        self.prev_time = curr_time

        # Refresh audio telemetry every ~1.2s
        if curr_time - self._last_vol_check > 1.2:
            self._last_vol_check = curr_time
            vol, muted = self.os_ctrl.get_volume_info()
            self.system_volume = vol
            self.system_muted = muted

        # =========================================================
        # 1. FACE EMOTION AI PIPELINE
        # =========================================================
        face_processed = False
        if self.mode in ('all', 'emotion', 'face_only') or (self.mode in ('drawing', 'gesture_only') and self.frame_count % 3 == 0):
            if self.has_face_landmarker:
                face_result = self.face_landmarker.detect(mp_image)
                if face_result.face_landmarks and len(face_result.face_landmarks) > 0:
                    face_processed = True
                    self.faces_detected = len(face_result.face_landmarks)
                    face_lms = face_result.face_landmarks[0]

                    if face_result.face_blendshapes and len(face_result.face_blendshapes) > 0:
                        self.current_emotion, self.emotion_confidence, self.smile_percentage = \
                            self._process_emotions_from_blendshapes(face_result.face_blendshapes[0])

                    xs = [lm.x * w for lm in face_lms]
                    ys = [lm.y * h for lm in face_lms]
                    bx1, bx2 = int(min(xs)), int(max(xs))
                    by1, by2 = int(min(ys)), int(max(ys))
                    pad_x = int((bx2 - bx1) * 0.12)
                    pad_y = int((by2 - by1) * 0.15)
                    fx1, fx2 = max(0, bx1 - pad_x), min(w, bx2 + pad_x)
                    fy1, fy2 = max(0, by1 - pad_y), min(h, by2 + pad_y)

                    em_color = self.emotion_color_map.get(self.current_emotion, (220, 230, 240))
                    cv2.rectangle(frame, (fx1, fy1), (fx2, fy2), em_color, 2)

                    corner_len = 16
                    for cx, cy, dx, dy in [
                        (fx1, fy1, 1, 1), (fx2, fy1, -1, 1),
                        (fx1, fy2, 1, -1), (fx2, fy2, -1, -1)
                    ]:
                        cv2.line(frame, (cx, cy), (cx + dx * corner_len, cy), (255, 255, 255), 3)
                        cv2.line(frame, (cx, cy), (cx, cy + dy * corner_len), (255, 255, 255), 3)

                    tag_w, tag_h = 210, 26
                    tag_y1 = max(58 if self.mode in ('drawing', 'all') else 10, fy1 - tag_h - 4)
                    cv2.rectangle(frame, (fx1, tag_y1), (fx1 + tag_w, tag_y1 + tag_h), (20, 24, 34), -1)
                    cv2.rectangle(frame, (fx1, tag_y1), (fx1 + tag_w, tag_y1 + tag_h), em_color, 1)
                    conf_pct = int(self.emotion_confidence * 100)
                    em_ascii = self.current_emotion.encode('ascii', 'ignore').decode('ascii').strip()
                    cv2.putText(frame, f"{em_ascii} ({conf_pct}%)", (fx1 + 8, tag_y1 + 18),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.48, em_color, 2)
                else:
                    self.faces_detected = 0

            if not face_processed and self.mode in ('all', 'emotion', 'face_only'):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.2, minNeighbors=5, minSize=(60, 60))
                self.faces_detected = len(faces)
                for (x, y, fw, fh) in faces:
                    em_text = "Neutral"
                    em_col = (220, 230, 240)
                    if self.smile_cascade is not None:
                        roi_gray = gray[y:y + fh, x:x + fw]
                        smiles = self.smile_cascade.detectMultiScale(roi_gray, scaleFactor=1.7, minNeighbors=22)
                        if len(smiles) > 0:
                            em_text = "Happy"
                            em_col = (50, 255, 120)
                            self.smile_percentage = 80
                    cv2.rectangle(frame, (x, y), (x + fw, y + fh), em_col, 2)
                    cv2.putText(frame, em_text, (x + 6, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.50, em_col, 2)

        # =========================================================
        # 2. HAND GESTURE, AIR MOUSE & AIR DRAWING PIPELINE
        # =========================================================
        hand_detected = False
        if self.mode in ('all', 'drawing', 'gesture_only', 'air_mouse'):
            result = self.gesture_recognizer.recognize(mp_image)

            mp_gesture = "None"
            if result.gestures and len(result.gestures) > 0:
                mp_gesture = result.gestures[0][0].category_name

            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                hand_detected = True
                lms = result.hand_landmarks[0]

                if not self.blackboard_mode:
                    self._draw_hand_landmarks(frame, lms)

                self.current_gesture = self._classify_detailed_gesture(mp_gesture, lms)

                # --- MODE A: GESTURE TASKS (OS / PRESENTATION / BROWSER) ---
                if self.mode == 'gesture_only':
                    self._handle_gesture_tasks(frame, self.current_gesture, lms)

                # --- MODE B: AIR MOUSE ---
                elif self.mode == 'air_mouse':
                    self._handle_air_mouse(frame, self.current_gesture, lms)

                # --- MODE C: AIR CANVAS (drawing or all) ---
                elif self.mode in ('drawing', 'all'):
                    ix, iy = int(lms[8].x * w), int(lms[8].y * h)
                    mx, my = int(lms[12].x * w), int(lms[12].y * h)
                    index_up = lms[8].y < lms[6].y
                    middle_up = lms[12].y < lms[10].y
                    ring_up = lms[16].y < lms[14].y
                    pinky_up = lms[20].y < lms[18].y

                    if index_up and middle_up and not ring_up:
                        self.drawing_state = "Hover / Select"
                        self.prev_x, self.prev_y = 0, 0
                        cx, cy = (ix + mx) // 2, (iy + my) // 2
                        cv2.circle(frame, (cx, cy), 18, (255, 255, 255), 2)
                        cv2.circle(frame, (cx, cy), 8, self.current_color, -1)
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
                                cv2.circle(frame, (smooth_x, smooth_y), self.brush_size + 4, self.current_color, 2)
                                cv2.circle(frame, (smooth_x, smooth_y), 4, (255, 255, 255), -1)
                            self.prev_x, self.prev_y = smooth_x, smooth_y
                        else:
                            self.prev_x, self.prev_y = 0, 0
                            self.drawing_state = "Hover / Select"
                    elif not index_up and not middle_up and not ring_up and not pinky_up:
                        self.drawing_state = "Fist Eraser 🧹"
                        self.prev_x, self.prev_y = 0, 0
                        wrist_x, wrist_y = int(lms[0].x * w), int(lms[0].y * h)
                        cv2.circle(self.canvas, (wrist_x, wrist_y), 45, (0, 0, 0), -1)
                        cv2.circle(frame, (wrist_x, wrist_y), 45, (100, 100, 240), 2)
                        cv2.putText(frame, "RUBBING", (wrist_x - 35, wrist_y - 50),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (120, 120, 255), 2)
                    elif all([index_up, middle_up, ring_up, pinky_up]):
                        self.drawing_state = "Open Palm (Hover)"
                        self.prev_x, self.prev_y = 0, 0
                    else:
                        self.drawing_state = "Hover"
                        self.prev_x, self.prev_y = 0, 0

        if not hand_detected:
            self.prev_x, self.prev_y = 0, 0
            self.drawing_state = "Standby"
            self.mouse_state_label = "No Hand"
            self.current_gesture = "None"
            self.hold_gesture = None
            self.hold_progress = 0.0
            self.hold_fired = False
            self.palm_x_history.clear()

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

        # Draw Action Toast & Telemetry HUD
        self._draw_action_toast(frame)
        self._draw_hud(frame)

        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buffer.tobytes()

    def _normalize_camera_source(self, source):
        """Accepts int index (0, 1) or IP camera host/URL and normalizes to OpenCV VideoCapture input."""
        if isinstance(source, int):
            return source
        src = str(source).strip()
        if src.isdigit():
            return int(src)
        if not src.startswith(("http://", "https://", "rtsp://")):
            src = "http://" + src
        # If user passed base IP Webcam address without path (e.g. http://192.168.31.211:8080), append /video
        if src.startswith(("http://", "https://")):
            rest = src.split("://", 1)[1]
            if "/" not in rest:
                src = src + "/video"
            elif rest.endswith("/"):
                src = src + "video"
        return src

    def _open_camera_unlocked(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.cap = cv2.VideoCapture(self.camera_source)
        self.is_camera_open = self.cap.isOpened()
        if self.is_camera_open:
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            if isinstance(self.camera_source, int):
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                self.cap.set(cv2.CAP_PROP_FPS, 30)
            logger.info(f"Camera initialized successfully: {self.camera_source}")
        else:
            logger.warning(f"Camera could not be opened ({self.camera_source}). Fallback test frame will be rendered.")

    def _open_camera(self):
        with self.cam_lock:
            self._open_camera_unlocked()

    def set_camera_source(self, source):
        normalized = self._normalize_camera_source(source)
        with self.cam_lock:
            self.camera_source = normalized
            self._open_camera_unlocked()
        return self.is_camera_open, str(self.camera_source)

    def set_mode(self, new_mode):
        if new_mode in ['drawing', 'all', 'emotion', 'gesture_only', 'air_mouse', 'face_only']:
            self.mode = new_mode
            self.prev_x, self.prev_y = 0, 0
            self.hold_gesture = None
            self.hold_progress = 0.0
            logger.info(f"System mode switched to: {new_mode}")

    def set_gesture_profile(self, profile_name):
        if profile_name in GESTURE_PROFILES:
            self.gesture_profile = profile_name
            self.hold_gesture = None
            self.hold_progress = 0.0
            logger.info(f"Gesture profile switched to: {profile_name}")

    def set_custom_url(self, url):
        if url and (url.startswith("http://") or url.startswith("https://")):
            self.custom_url = url
        elif url:
            self.custom_url = "https://" + url

    def toggle_actions(self, enabled):
        self.actions_enabled = bool(enabled)

    def release(self):
        with self.cam_lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
            self.is_camera_open = False
