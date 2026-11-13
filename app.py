import atexit
from flask import Flask, render_template, Response, jsonify, request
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
        "fps": round(vision.fps, 1),
        "mode": vision.mode,
        "actions_enabled": vision.actions_enabled
    })

@app.route('/api/mode', methods=['POST'])
def update_mode():
    data = request.get_json() or {}
    new_mode = data.get('mode', 'all')
    vision.set_mode(new_mode)
    return jsonify({"status": "success", "active_mode": vision.mode})

@app.route('/api/toggle_actions', methods=['POST'])
def toggle_actions():
    data = request.get_json() or {}
    enabled = data.get('enabled', True)
    vision.toggle_actions(enabled)
    return jsonify({"status": "success", "actions_enabled": vision.actions_enabled})

if __name__ == '__main__':
    print("=" * 60)
    print("🚀 VisionSync Server Starting on http://localhost:5000")
    print("   Tech Stack: Flask, OpenCV, MediaPipe, PyAutoGUI")
    print("=" * 60)
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)
