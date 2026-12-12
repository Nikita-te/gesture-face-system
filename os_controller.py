import os
import re
import time
import shutil
import logging
import subprocess
import webbrowser

logger = logging.getLogger("OSController")

# X11 Keysyms
KEYSYMS = {
    "volume_down": 0x1008FF11,
    "volume_mute": 0x1008FF12,
    "volume_up": 0x1008FF13,
    "play_pause": 0x1008FF14,
    "prev_track": 0x1008FF16,
    "next_track": 0x1008FF17,
    "alt_l": 0xFFE9,
    "ctrl_l": 0xFFE3,
    "shift_l": 0xFFE1,
    "tab": 0xFF09,
    "left": 0xFF51,
    "up": 0xFF52,
    "right": 0xFF53,
    "down": 0xFF54,
    "page_up": 0xFF55,
    "page_down": 0xFF56,
    "f5": 0xFFC2,
    "space": 0x0020,
    "plus": 0x002B,
    "minus": 0x002D,
}

HAS_XLIB = False
try:
    import Xlib.display
    import Xlib.X as X
    from Xlib.ext import xtest
    HAS_XLIB = True
except Exception as e:
    logger.warning(f"python-xlib not available: {e}")

HAS_PYAUTOGUI = False
try:
    import pyautogui
    pyautogui.PAUSE = 0.02
    pyautogui.FAILSAFE = False
    HAS_PYAUTOGUI = True
except (Exception, SystemExit):
    pass


class OSController:
    """
    Cross-tool Linux X11 + Native CLI OS automation engine.
    Works out-of-the-box via python-xlib (XTEST) and PulseAudio/PipeWire CLI
    even when tkinter/PyAutoGUI is unavailable.
    """

    def __init__(self, screenshot_dir="screenshots"):
        self.screenshot_dir = os.path.abspath(screenshot_dir)
        os.makedirs(self.screenshot_dir, exist_ok=True)

        self.display = None
        self.screen_w = 1920
        self.screen_h = 1080
        self._connect_x11()

    def _connect_x11(self):
        if not HAS_XLIB:
            return
        try:
            disp_name = os.environ.get("DISPLAY") or ":0"
            d = Xlib.display.Display(disp_name)
            ext = d.query_extension("XTEST")
            if ext and ext.present:
                self.display = d
                scr = d.screen()
                self.screen_w = scr.width_in_pixels
                self.screen_h = scr.height_in_pixels
                logger.info(f"X11 XTEST connected ({self.screen_w}x{self.screen_h}).")
        except Exception as e:
            logger.warning(f"Could not connect to X11 display: {e}")
            self.display = None

    # ------------------------------------------
    # Mouse & Scroll Controls
    # ------------------------------------------
    def move_mouse(self, x, y):
        x = max(0, min(int(x), self.screen_w - 1))
        y = max(0, min(int(y), self.screen_h - 1))
        if self.display:
            try:
                xtest.fake_input(self.display, X.MotionNotify, x=x, y=y)
                self.display.sync()
                return True
            except Exception as e:
                logger.debug(f"X11 move_mouse error: {e}")
        if HAS_PYAUTOGUI:
            pyautogui.moveTo(x, y)
            return True
        return False

    def mouse_click(self, button=1):
        """button: 1 = Left, 2 = Middle, 3 = Right"""
        if self.display:
            try:
                xtest.fake_input(self.display, X.ButtonPress, button)
                xtest.fake_input(self.display, X.ButtonRelease, button)
                self.display.sync()
                return True
            except Exception as e:
                logger.debug(f"X11 click error: {e}")
        if HAS_PYAUTOGUI:
            pyautogui.click(button="left" if button == 1 else "right")
            return True
        return False

    def scroll(self, steps):
        """Positive steps = scroll up, Negative steps = scroll down."""
        if steps == 0:
            return False
        button = 4 if steps > 0 else 5
        count = abs(int(steps))
        if self.display:
            try:
                for _ in range(count):
                    xtest.fake_input(self.display, X.ButtonPress, button)
                    xtest.fake_input(self.display, X.ButtonRelease, button)
                self.display.sync()
                return True
            except Exception as e:
                logger.debug(f"X11 scroll error: {e}")
        if HAS_PYAUTOGUI:
            pyautogui.scroll(steps)
            return True
        return False

    # ------------------------------------------
    # Keyboard Controls
    # ------------------------------------------
    def press_key(self, key_name):
        sym = KEYSYMS.get(key_name)
        if not sym:
            return False
        if self.display:
            try:
                kc = self.display.keysym_to_keycode(sym)
                if kc:
                    xtest.fake_input(self.display, X.KeyPress, kc)
                    xtest.fake_input(self.display, X.KeyRelease, kc)
                    self.display.sync()
                    return True
            except Exception as e:
                logger.debug(f"X11 press_key error: {e}")
        if HAS_PYAUTOGUI:
            pyautogui.press(key_name)
            return True
        return False

    def hotkey(self, *key_names):
        if not self.display:
            return False
        try:
            keycodes = []
            for name in key_names:
                sym = KEYSYMS.get(name)
                if not sym:
                    return False
                kc = self.display.keysym_to_keycode(sym)
                if not kc:
                    return False
                keycodes.append(kc)

            for kc in keycodes:
                xtest.fake_input(self.display, X.KeyPress, kc)
            for kc in reversed(keycodes):
                xtest.fake_input(self.display, X.KeyRelease, kc)
            self.display.sync()
            return True
        except Exception as e:
            logger.debug(f"X11 hotkey error: {e}")
            return False

    # ------------------------------------------
    # Audio & Media Controls
    # ------------------------------------------
    def get_volume_info(self):
        """Returns (volume_percent: int, is_muted: bool)."""
        vol = None
        muted = False
        if shutil.which("pactl"):
            try:
                out = subprocess.check_output(
                    ["pactl", "get-sink-volume", "@DEFAULT_SINK@"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                m = re.search(r"(\d+)%", out)
                if m:
                    vol = int(m.group(1))
                mute_out = subprocess.check_output(
                    ["pactl", "get-sink-mute", "@DEFAULT_SINK@"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                muted = "yes" in mute_out.lower()
                return vol, muted
            except Exception:
                pass

        if shutil.which("wpctl"):
            try:
                out = subprocess.check_output(
                    ["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"],
                    text=True,
                    stderr=subprocess.DEVNULL,
                )
                m = re.search(r"([\d.]+)", out)
                if m:
                    vol = int(float(m.group(1)) * 100)
                muted = "MUTED" in out
                return vol, muted
            except Exception:
                pass
        return vol, muted

    def volume_up(self, step=5):
        if shutil.which("pactl"):
            cur, muted = self.get_volume_info()
            if muted:
                subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "0"], check=False)
            new_vol = min(100, (cur or 0) + step)
            subprocess.run(
                ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{new_vol}%"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"🔊 Volume: {new_vol}%"
        if shutil.which("wpctl"):
            subprocess.run(["wpctl", "set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", f"{step}%+"], check=False)
            vol, _ = self.get_volume_info()
            return f"🔊 Volume: {vol if vol is not None else '+'}%"
        if shutil.which("amixer"):
            subprocess.run(["amixer", "-D", "pulse", "sset", "Master", f"{step}%+"], check=False)
            return "🔊 Volume Up"
        self.press_key("volume_up")
        return "🔊 Volume Up"

    def volume_down(self, step=5):
        if shutil.which("pactl"):
            cur, _ = self.get_volume_info()
            new_vol = max(0, (cur if cur is not None else 50) - step)
            subprocess.run(
                ["pactl", "set-sink-volume", "@DEFAULT_SINK@", f"{new_vol}%"],
                check=False,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            return f"🔉 Volume: {new_vol}%"
        if shutil.which("wpctl"):
            subprocess.run(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{step}%-"], check=False)
            vol, _ = self.get_volume_info()
            return f"🔉 Volume: {vol if vol is not None else '-'}%"
        if shutil.which("amixer"):
            subprocess.run(["amixer", "-D", "pulse", "sset", "Master", f"{step}%-"], check=False)
            return "🔉 Volume Down"
        self.press_key("volume_down")
        return "🔉 Volume Down"

    def toggle_mute(self):
        if shutil.which("pactl"):
            subprocess.run(["pactl", "set-sink-mute", "@DEFAULT_SINK@", "toggle"], check=False)
            vol, muted = self.get_volume_info()
            return "🔇 Audio Muted" if muted else f"🔊 Unmuted ({vol}%)"
        if shutil.which("wpctl"):
            subprocess.run(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", "toggle"], check=False)
            vol, muted = self.get_volume_info()
            return "🔇 Audio Muted" if muted else f"🔊 Unmuted ({vol}%)"
        self.press_key("volume_mute")
        return "🔇 Mute Toggled"

    def media_play_pause(self):
        if shutil.which("playerctl"):
            subprocess.run(["playerctl", "play-pause"], check=False)
            return "⏯️ Media Play / Pause"
        if self.press_key("play_pause"):
            return "⏯️ Media Play / Pause"
        self.press_key("space")
        return "⏯️ Play / Pause"

    def media_next(self):
        if shutil.which("playerctl"):
            subprocess.run(["playerctl", "next"], check=False)
            return "⏭️ Next Track"
        self.press_key("next_track")
        return "⏭️ Next Track"

    def media_prev(self):
        if shutil.which("playerctl"):
            subprocess.run(["playerctl", "previous"], check=False)
            return "⏮️ Previous Track"
        self.press_key("prev_track")
        return "⏮️ Previous Track"

    # ------------------------------------------
    # Slides, Browser & Desktop Tasks
    # ------------------------------------------
    def next_slide(self):
        self.press_key("right")
        return "➡️ Next Slide / Page"

    def prev_slide(self):
        self.press_key("left")
        return "⬅️ Previous Slide / Page"

    def next_tab(self):
        self.hotkey("ctrl_l", "tab")
        return "🗂️ Next Browser Tab"

    def prev_tab(self):
        self.hotkey("ctrl_l", "shift_l", "tab")
        return "🗂️ Prev Browser Tab"

    def switch_window(self):
        self.hotkey("alt_l", "tab")
        return "🪟 Switched Window (Alt+Tab)"

    def zoom_in(self):
        self.hotkey("ctrl_l", "plus")
        return "🔍 Zoom In"

    def zoom_out(self):
        self.hotkey("ctrl_l", "minus")
        return "🔎 Zoom Out"

    def open_url(self, url="https://github.com"):
        webbrowser.open_new_tab(url)
        return f"🌐 Opened {url.replace('https://', '')}"

    def take_screenshot(self):
        ts = time.strftime("%Y%m%d_%H%M%S")
        filename = f"gesture_snap_{ts}.png"
        filepath = os.path.join(self.screenshot_dir, filename)

        if shutil.which("gnome-screenshot"):
            try:
                res = subprocess.run(
                    ["gnome-screenshot", "-f", filepath],
                    timeout=5,
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if res.returncode == 0 and os.path.exists(filepath):
                    return f"📸 Saved {filename}", filename
            except Exception as e:
                logger.warning(f"gnome-screenshot failed: {e}")

        # Fallback: capture root window via python-xlib + OpenCV
        if self.display:
            try:
                import numpy as np
                import cv2
                root = self.display.screen().root
                raw = root.get_image(0, 0, self.screen_w, self.screen_h, X.ZPixmap, 0xFFFFFFFF)
                arr = np.frombuffer(raw.data, dtype=np.uint8).reshape(self.screen_h, self.screen_w, 4)
                bgr = arr[:, :, :3]
                cv2.imwrite(filepath, bgr)
                return f"📸 Saved {filename}", filename
            except Exception as e:
                logger.warning(f"X11 screenshot fallback failed: {e}")

        return "❌ Screenshot Failed", None
