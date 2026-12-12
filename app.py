import atexit
import io
import os
from flask import Flask, render_template, Response, jsonify, request, send_file, send_from_directory
from camera import VisionSystem, GESTURE_PROFILES

app = Flask(__name__)
vision = VisionSystem()

# Ensure camera is released on shutdown
atexit.register(vision.release)


def gen_frames():
    """Video streaming generator function (MJPEG over HTTP)."""
    while True:
        frame_bytes = vision.process_frame()
        if frame_bytes is None:
            break
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


@app.route('/')
def index():
    return render_template('index.html', profiles=GESTURE_PROFILES)


@app.route('/video_feed')
def video_feed():
    resp = Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')
    resp.headers['Cache-Control'] = 'no-store, no-cache, must-revalidate, max-age=0'
    resp.headers['Pragma'] = 'no-cache'
    resp.headers['X-Accel-Buffering'] = 'no'
    return resp


@app.route('/api/status')
def get_status():
    vision.refresh_audio_async()
    return jsonify({
        "gesture": vision.current_gesture,
        "faces_detected": vision.faces_detected,
        "emotion": vision.current_emotion,
        "emotion_confidence": int(vision.emotion_confidence * 100),
        "smile_percentage": vision.smile_percentage,
        "fps": round(vision.fps, 1),
        "latency_ms": round(vision.latency_ms, 1),
        "mode": vision.mode,
        "gesture_profile": vision.gesture_profile,
        "actions_enabled": vision.actions_enabled,
        "hold_progress": int(vision.hold_progress * 100),
        "last_action_toast": vision.last_action_toast,
        "action_history": list(vision.action_history),
        "system_volume": vision.system_volume,
        "system_muted": vision.system_muted,
        "mouse_state": vision.mouse_state_label,
        "last_screenshot": vision.last_screenshot,
        "custom_url": vision.custom_url,
        "drawing_state": vision.drawing_state,
        "current_color": vision.current_color_name,
        "brush_size": vision.brush_size,
        "blackboard_mode": vision.blackboard_mode,
        "camera_source": str(vision.camera_source),
        "camera_connected": vision.is_camera_open
    })


@app.route('/api/mode', methods=['POST'])
def update_mode():
    data = request.get_json() or {}
    new_mode = data.get('mode', 'drawing')
    vision.set_mode(new_mode)
    return jsonify({"status": "success", "active_mode": vision.mode})


@app.route('/api/toggle_actions', methods=['POST'])
def toggle_actions():
    data = request.get_json() or {}
    enabled = data.get('enabled', True)
    vision.toggle_actions(enabled)
    return jsonify({"status": "success", "actions_enabled": vision.actions_enabled})


# ==========================================
# 🎮 GESTURE TASK & PROFILE ENDPOINTS
# ==========================================
@app.route('/api/gesture/profile', methods=['POST'])
def set_gesture_profile():
    data = request.get_json() or {}
    profile = data.get('profile', 'os_media')
    vision.set_gesture_profile(profile)
    return jsonify({
        "status": "success",
        "gesture_profile": vision.gesture_profile,
        "mappings": GESTURE_PROFILES.get(vision.gesture_profile, {}).get("mappings", [])
    })


@app.route('/api/gesture/url', methods=['POST'])
def set_custom_url():
    data = request.get_json() or {}
    url = (data.get('url') or '').strip()
    vision.set_custom_url(url)
    return jsonify({"status": "success", "custom_url": vision.custom_url})


@app.route('/api/camera/source', methods=['POST'])
def set_camera_source():
    data = request.get_json() or {}
    source = data.get('source', '0')
    ok, active_src = vision.set_camera_source(source)
    return jsonify({
        "status": "success" if ok else "fallback",
        "connected": ok,
        "camera_source": active_src
    })


@app.route('/api/camera/optimize_ipcam', methods=['POST'])
def optimize_ipcam():
    data = request.get_json() or {}
    res = data.get('resolution', '640x480')
    qual = int(data.get('quality', 45))
    ok, info = vision.optimize_ip_cam(res, qual)
    return jsonify({"status": "success" if ok else "error", "detail": info})


@app.route('/screenshots/<path:filename>')
def get_screenshot(filename):
    safe_name = os.path.basename(filename)
    return send_from_directory(vision.os_ctrl.screenshot_dir, safe_name)


# ==========================================
# 🎨 AIR CANVAS REST ENDPOINTS
# ==========================================
@app.route('/api/canvas/clear', methods=['POST'])
def clear_canvas():
    vision.clear_canvas()
    return jsonify({"status": "success", "message": "Canvas cleared"})


@app.route('/api/canvas/color', methods=['POST'])
def set_canvas_color():
    data = request.get_json() or {}
    color_name = data.get('color', 'cyan')
    vision.set_color(color_name)
    return jsonify({"status": "success", "current_color": vision.current_color_name})


@app.route('/api/canvas/brush_size', methods=['POST'])
def set_brush_size():
    data = request.get_json() or {}
    size = int(data.get('size', 6))
    vision.set_brush_size(size)
    return jsonify({"status": "success", "brush_size": vision.brush_size})


@app.route('/api/canvas/blackboard', methods=['POST'])
def toggle_blackboard():
    data = request.get_json() or {}
    enabled = data.get('enabled', None)
    is_bb = vision.toggle_blackboard(enabled)
    return jsonify({"status": "success", "blackboard_mode": is_bb})


@app.route('/api/canvas/download')
def download_canvas():
    img_bytes = vision.get_canvas_image()
    if img_bytes is None:
        return "No canvas available", 400
    return send_file(
        io.BytesIO(img_bytes),
        mimetype='image/png',
        as_attachment=True,
        download_name='air_drawing.png'
    )


if __name__ == '__main__':
    print("=" * 60)
    print("🚀 VisionSync Server Starting on http://localhost:5000")
    print("   Air Canvas, Gesture Tasks, Air Mouse & Emotion AI")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
