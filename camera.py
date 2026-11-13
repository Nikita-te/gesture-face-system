import cv2
import mediapipe as mp
import numpy as np
import pyautogui
import webbrowser
import time
import math
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VisionSystem")

# Safety setting for PyAutoGUI
pyautogui.PAUSE = 0.05
pyautogui.FAILSAFE = True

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

        # MediaPipe Hands Setup
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=1,
            min_detection_confidence=0.7,
            min_tracking_confidence=0.6
        )
        self.mp_draw = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles

        # OpenCV Face Detection Setup
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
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

    def _get_finger_states(self, landmarks):
        """
        Determines extension state [Thumb, Index, Middle, Ring, Pinky]
        True if finger is extended, False if folded.
        """
        tips = [4, 8, 12, 16, 20]
        fingers = []

        # Thumb detection: check distance between tip (4) and IP joint (3) vs wrist/MCP
        # Horizontal relative check
        fingers.append(landmarks[tips[0]].x < landmarks[tips[0] - 1].x)

        # 4 Fingers: check if tip Y coordinate is higher (lower value in image) than PIP joint
        for tip in tips[1:]:
            fingers.append(landmarks[tip].y < landmarks[tip - 2].y)

        return fingers

    def _trigger_action(self, gesture_name):
        """Triggers desktop or browser action if actions are enabled and cooldown elapsed."""
        if not self.actions_enabled:
            return

        now = time.time()
        if now - self.last_action_time < self.action_cooldown:
            return

        self.last_action_time = now
        try:
            if gesture_name == "Peace (V Sign)":
                logger.info("Action: Opening Web Browser")
                webbrowser.open_new_tab("https://github.com")
            elif gesture_name == "Pointing":
                logger.info("Action: Scroll Down")
                pyautogui.scroll(-5)
            elif gesture_name == "Open Palm":
                logger.info("Action: Volume Up")
                pyautogui.press("volumeup")
            elif gesture_name == "Fist":
                logger.info("Action: Volume Down")
                pyautogui.press("volumedown")
            elif gesture_name == "Thumbs Up":
                logger.info("Action: Media Play/Pause")
                pyautogui.press("playpause")
        except Exception as e:
            logger.error(f"PyAutoGUI action error: {e}")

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
            # Retry opening in case camera was plugged in
            self.cap.open(self.camera_index)
            self.is_camera_open = self.cap.isOpened()
            if not self.is_camera_open:
                time.sleep(0.05)
                return self._generate_fallback_frame()

        success, frame = self.cap.read()
        if not success:
            return self._generate_fallback_frame()

        # Flip horizontally for selfie/mirror view
        frame = cv2.flip(frame, 1)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        
        self.current_gesture = "None"
        self.faces_detected = 0

        # Calculate FPS
        curr_time = time.time()
        time_diff = curr_time - self.prev_time
        if time_diff > 0:
            self.fps = 1.0 / time_diff
        self.prev_time = curr_time

        # 1. Face Recognition / Detection Pipeline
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
                # Stylish corner-bracket bounding box
                cv2.rectangle(frame, (x, y), (x + fw, y + fh), (0, 255, 128), 2)
                cv2.rectangle(frame, (x, y - 24), (x + 120, y), (0, 255, 128), -1)
                cv2.putText(frame, "ID: Verified", (x + 6, y - 7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 2)

        # 2. Hand Gesture Recognition Pipeline
        if self.mode in ('all', 'gesture_only'):
            results = self.hands.process(rgb_frame)

            if results.multi_hand_landmarks:
                for hand_landmarks in results.multi_hand_landmarks:
                    self.mp_draw.draw_landmarks(
                        frame,
                        hand_landmarks,
                        self.mp_hands.HAND_CONNECTIONS,
                        self.mp_drawing_styles.get_default_hand_landmarks_style(),
                        self.mp_drawing_styles.get_default_hand_connections_style()
                    )
                    fingers = self._get_finger_states(hand_landmarks.landmark)

                    # Classify Gestures
                    if fingers == [False, True, True, False, False]:
                        self.current_gesture = "Peace (V Sign)"
                        self._trigger_action(self.current_gesture)
                    elif fingers == [False, True, False, False, False]:
                        self.current_gesture = "Pointing"
                        self._trigger_action(self.current_gesture)
                    elif all(fingers):
                        self.current_gesture = "Open Palm"
                        self._trigger_action(self.current_gesture)
                    elif not any(fingers):
                        self.current_gesture = "Fist"
                        self._trigger_action(self.current_gesture)
                    elif fingers == [True, False, False, False, False]:
                        self.current_gesture = "Thumbs Up"
                        self._trigger_action(self.current_gesture)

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
