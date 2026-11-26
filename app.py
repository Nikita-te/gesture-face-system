import atexit
from flask import Flask, render_template, Response, jsonify, request, send_file
import io
from camera import VisionSystem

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
    return render_template('index.html')

@app.route('/video_feed')
def video_feed():
    return Response(gen_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/status')
def get_status():
    return jsonify({
        "gesture": vision.current_gesture,
        "faces_detected": vision.faces_detected,
        "emotion": vision.current_emotion,
        "emotion_confidence": int(vision.emotion_confidence * 100),
        "smile_percentage": vision.smile_percentage,
        "fps": round(vision.fps, 1),
        "mode": vision.mode,
        "actions_enabled": vision.actions_enabled,
        "drawing_state": vision.drawing_state,
        "current_color": vision.current_color_name,
        "brush_size": vision.brush_size,
        "blackboard_mode": vision.blackboard_mode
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
    print("   Air Canvas & Gesture Recognition System")
    print("   Tech Stack: Flask, OpenCV, MediaPipe, PyAutoGUI")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
