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
        self.mode = 'drawing'  # 'drawing', 'all', 'gesture_only', 'face_only'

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
        self.blackboard_mode = False  # False: live webcam overlay, True: dark slate blackboard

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
        # Create dark background for transparent areas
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
        # Top glassmorphic bar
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

            # Center text in button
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
        if not self.actions_enabled or self.mode == 'drawing':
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
        cv2.rectangle(frame, (10, 370), (280, 470), (20, 24, 34), -1)
        cv2.rectangle(frame, (10, 370), (280, 470), (50, 60, 80), 1)

        # Status text
        cv2.putText(frame, f"FPS: {self.fps:.1f}", (20, 395),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 200), 2)
        cv2.putText(frame, f"Mode: {self.mode.upper()}", (20, 420),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2)
        
        if self.mode in ('drawing', 'all'):
            cv2.putText(frame, f"Pen: {self.drawing_state}", (20, 445),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 200, 100), 2)
        else:
            cv2.putText(frame, f"Gesture: {self.current_gesture}", (20, 445),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (100, 255, 100), 2)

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
        cv2.putText(frame, "CAM STANDBY / AIR CANVAS SIMULATION", (90, 220),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, (0, 200, 255), 2)
        cv2.putText(frame, "Connect webcam to wave in the air and draw!", (110, 260),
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

        # 1. Face Detection Pipeline (if enabled)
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

        # 2. Hand Gesture & Air Drawing Pipeline
        hand_detected = False
        if self.mode in ('all', 'drawing', 'gesture_only'):
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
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
                
                # Only trigger desktop actions when not in pure drawing mode
                if self.mode != 'drawing' and self.current_gesture not in ("None", "Unrecognized"):
                    self._trigger_action(self.current_gesture)

            # Process 21 hand landmarks for Air Drawing
            if result.hand_landmarks and len(result.hand_landmarks) > 0:
                hand_detected = True
                hand_lms = result.hand_landmarks[0]
                
                # Draw skeleton if not in pure blackboard mode
                if not self.blackboard_mode:
                    self._draw_hand_landmarks(frame, hand_lms)

                # Extract key finger tip and PIP coordinates
                # Landmarks: 4: Thumb, 8: Index, 12: Middle, 16: Ring, 20: Pinky
                lms = hand_lms
                ix, iy = int(lms[8].x * w), int(lms[8].y * h)
                mx, my = int(lms[12].x * w), int(lms[12].y * h)
                
                # Check extension (tip Y lower than PIP joint Y in image space)
                index_up = lms[8].y < lms[6].y
                middle_up = lms[12].y < lms[10].y
                ring_up = lms[16].y < lms[14].y
                pinky_up = lms[20].y < lms[18].y
                thumb_up = lms[4].y < lms[3].y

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

                            # Exponential smoothing for fluid air strokes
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
                # Digital blackboard slate
                slate = np.zeros_like(frame)
                slate[:] = (22, 26, 35)
                slate_bg = cv2.bitwise_and(slate, slate, mask=mask_inv)
                canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
                frame = cv2.add(slate_bg, canvas_fg)
            else:
                # Live webcam overlay
                frame_bg = cv2.bitwise_and(frame, frame, mask=mask_inv)
                canvas_fg = cv2.bitwise_and(self.canvas, self.canvas, mask=mask)
                frame = cv2.add(frame_bg, canvas_fg)

            # Draw virtual top palette buttons in drawing mode
            self._draw_palette_header(frame)

        # Draw Telemetry HUD
        self._draw_hud(frame)

        # Compress to JPEG
        ret, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
        return buffer.tobytes()

    def set_mode(self, new_mode):
        if new_mode in ['drawing', 'all', 'gesture_only', 'face_only']:
            self.mode = new_mode
            self.prev_x, self.prev_y = 0, 0
            logger.info(f"System mode switched to: {new_mode}")

    def toggle_actions(self, enabled):
        self.actions_enabled = enabled

    def release(self):
        if self.cap and self.is_camera_open:
            self.cap.release()
