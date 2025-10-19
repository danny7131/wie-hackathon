import cv2
import numpy as np
from scipy.spatial import distance as dist
import time
import serial
import mediapipe as mp
import requests
from flask import Flask, Response, jsonify, request
from flask_cors import CORS
import threading

# Flask app setup
app = Flask(__name__)
CORS(app)

# Configuration
EYE_AR_THRESH = 0.25  # Eye aspect ratio threshold for closed eyes
EYE_AR_CONSEC_FRAMES = 15  # Number of consecutive frames eyes must be closed (adjusted to match shootThres)
ESP32_CAM_URL = "http://192.168.4.1:81/stream"  # ESP32-CAM stream URL
SERVO_PORT = 'COM7'  # Adjust for your system
SERVO_BAUDRATE = 115200

# Timer Configuration
STUDY_TIME = 25 * 60  # Study time in seconds (default: 25 minutes)
BREAK_TIME = 5 * 60   # Break time in seconds (default: 5 minutes)

# Face tracking thresholds
LEFT_THRESHOLD = 300
RIGHT_THRESHOLD = 340
CENTER_MARGIN = 20  # pixels for center deadzone

# Global state variables
state = {
    'frame_counter': 0,
    'alert_triggered': False,
    'study_timer_start': None,
    'study_mode': 'STUDY',  # "STUDY" or "BREAK"
    'timer_paused': False,
    'last_alert_time': 0,
    'alert_cooldown': 30,
    'drowsiness_active': False,
    'current_ear': 0.0,
    'face_detected': False,
    'esp32_connected': False,
    'servo_connected': False,
    'system_running': False,
    'face_x': 0,
    'face_y': 0,
    'move_left': 0,
    'move_right': 0,
    'centered': 1,
    'eye_open': True,
    'fire': 0
}

# Servo connection
servo_serial = None

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles

face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# MediaPipe facial landmark indices for eyes
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [263, 387, 385, 362, 380, 373]

# Current frame for streaming
current_frame = None
frame_lock = threading.Lock()


def initialize_servo():
    """Initialize servo connection"""
    global servo_serial
    try:
        servo_serial = serial.Serial(SERVO_PORT, SERVO_BAUDRATE, timeout=1)
        time.sleep(0.5)
        state['servo_connected'] = True
        print("✓ Servo connection established")
    except Exception as e:
        print(f"Warning: Could not connect to servo controller: {e}")
        state['servo_connected'] = False


def _ear_from_landmarks(landmarks, idxs):
    """Compute Eye Aspect Ratio (EAR) for a 6-point eye."""
    pts = np.array([(landmarks[i].x, landmarks[i].y) for i in idxs], dtype=np.float32)
    v1 = np.linalg.norm(pts[1] - pts[5])   # vertical pair 1
    v2 = np.linalg.norm(pts[2] - pts[4])   # vertical pair 2
    h  = np.linalg.norm(pts[0] - pts[3])   # horizontal pair
    
    return 0.0 if h == 0 else (v1 + v2) / (2.0 * h)


def is_eye_open(face_mesh_result, open_threshold=0.25):
    """Return True if eyes are open using EAR, and return the EAR value."""
    if not face_mesh_result or not face_mesh_result.multi_face_landmarks:
        return False, 0.0
    
    lm = face_mesh_result.multi_face_landmarks[0].landmark
    L = _ear_from_landmarks(lm, LEFT_EYE_INDICES)
    R = _ear_from_landmarks(lm, RIGHT_EYE_INDICES)
    ear = 0.5 * (L + R)
    
    return ear >= open_threshold, ear


def send_servo_data(vert_coord, left, right, centered, fire):
    """Send tracking data to Arduino in the format: y,left,right,centered,fire,"""
    if servo_serial and servo_serial.is_open:
        try:
            output = f"{vert_coord},{left},{right},{centered},{fire},"
            servo_serial.write(output.encode('utf-8'))
            print(output)
            print(f"eye open: {state['eye_open']}")
            print(f"counter: {state['frame_counter']}")
        except Exception as e:
            print(f"Error sending servo data: {e}")


def format_time(seconds):
    """Format seconds into MM:SS display"""
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    return f"{minutes:02d}:{secs:02d}"


def get_timer_info():
    """Calculate timer information based on current mode"""
    if state['study_timer_start'] is None:
        return 0, "00:00", False
    
    if state['timer_paused']:
        elapsed = state.get('paused_elapsed', 0)
    else:
        elapsed = time.time() - state['study_timer_start']
    
    duration = STUDY_TIME if state['study_mode'] == "STUDY" else BREAK_TIME
    remaining = max(0, duration - elapsed)
    completed = remaining == 0
    
    return remaining, format_time(remaining), completed


def process_frame():
    """Main frame processing loop"""
    global current_frame
    
    # Open video capture with ESP32-CAM stream
    cap = cv2.VideoCapture(ESP32_CAM_URL, cv2.CAP_FFMPEG)
    
    if not cap.isOpened():
        print("Error: Could not open ESP32-CAM stream")
        state['esp32_connected'] = False
        return
    
    state['esp32_connected'] = True
    print("✓ ESP32-CAM connected")
    
    tess_spec = mp_style.get_default_face_mesh_tesselation_style()
    iris_spec = mp_draw.DrawingSpec(thickness=2, circle_radius=1)
    
    while state['system_running']:
        ok, frame = cap.read()
        if not ok:
            state['esp32_connected'] = False
            time.sleep(0.1)
            continue
        
        state['esp32_connected'] = True
        frame = cv2.flip(frame, 1)
        frame_height, frame_width = frame.shape[:2]
        
        # Get timer information
        if not state['timer_paused'] and state['study_timer_start'] is not None:
            remaining_time, time_display, timer_completed = get_timer_info()
            
            # Auto-switch modes when timer completes
            if timer_completed:
                if state['study_mode'] == "STUDY":
                    state['study_mode'] = "BREAK"
                    state['study_timer_start'] = time.time()
                    state['drowsiness_active'] = False
                else:
                    state['study_mode'] = "STUDY"
                    state['study_timer_start'] = time.time()
                    state['drowsiness_active'] = True
        
        # Update drowsiness detection status
        state['drowsiness_active'] = (state['study_mode'] == "STUDY") and (state['study_timer_start'] is not None)
        
        # Convert to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(rgb_frame)
        
        # Reset tracking values
        state['move_left'] = 0
        state['move_right'] = 0
        state['centered'] = 0
        
        if results.multi_face_landmarks:
            state['face_detected'] = True
            
            # Get face center position
            pts = results.multi_face_landmarks[0].landmark
            face_centre = pts[4]  # Nose tip
            x_px = int(round(face_centre.x * frame_width))
            y_px = int(round(face_centre.y * frame_height))
            
            state['face_x'] = x_px
            state['face_y'] = y_px
            
            # Draw face center
            cv2.circle(frame, (x_px, y_px), 5, (0, 255, 255), -1)
            
            # Determine tracking direction
            if x_px > RIGHT_THRESHOLD:
                state['move_right'] = 1
                state['move_left'] = 0
                state['centered'] = 0
            elif x_px < LEFT_THRESHOLD:
                state['move_left'] = 1
                state['move_right'] = 0
                state['centered'] = 0
            else:
                state['centered'] = 1
                state['move_right'] = 0
                state['move_left'] = 0
            
            # Draw face mesh
            for lm in results.multi_face_landmarks:
                mp_draw.draw_landmarks(
                    frame, lm, mp_face_mesh.FACEMESH_TESSELATION,
                    landmark_drawing_spec=None, connection_drawing_spec=tess_spec
                )
                mp_draw.draw_landmarks(
                    image=frame,
                    landmark_list=lm,
                    connections=mp_face_mesh.FACEMESH_IRISES,
                    landmark_drawing_spec=None,
                    connection_drawing_spec=iris_spec
                )
            
            # Check if eyes are open
            eye_open, ear = is_eye_open(results, open_threshold=EYE_AR_THRESH)
            state['eye_open'] = eye_open
            state['current_ear'] = ear
            
            # Eye closure detection (only during study mode)
            if not eye_open and state['drowsiness_active']:
                state['frame_counter'] += 1
            else:
                state['frame_counter'] = 0
                state['fire'] = 0
            
            # Trigger water gun if eyes closed too long
            if state['frame_counter'] >= EYE_AR_CONSEC_FRAMES and state['drowsiness_active']:
                current_time = time.time()
                if current_time - state['last_alert_time'] > state['alert_cooldown']:
                    state['fire'] = 1
                    state['last_alert_time'] = current_time
                    state['alert_triggered'] = True
                    print("🚨 DROWSINESS ALERT - Water gun triggered!")
            else:
                state['fire'] = 0
                if state['drowsiness_active']:
                    state['alert_triggered'] = False
        else:
            state['face_detected'] = False
            state['frame_counter'] = 0
            state['fire'] = 0
            state['centered'] = 1
        
        # Send data to Arduino
        send_servo_data(
            state['face_y'],
            state['move_left'],
            state['move_right'],
            state['centered'],
            state['fire']
        )
        
        # Store frame for streaming
        with frame_lock:
            current_frame = frame.copy()
        
        time.sleep(0.03)  # ~30 fps
    
    cap.release()
    print("Camera released")


def generate_frames():
    """Generate frames for video streaming"""
    while True:
        with frame_lock:
            if current_frame is None:
                time.sleep(0.1)
                continue
            frame = current_frame.copy()
        
        ret, buffer = cv2.imencode('.jpg', frame)
        if not ret:
            continue
            
        frame_bytes = buffer.tobytes()
        
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')


# Flask API endpoints

@app.route('/video_feed')
def video_feed():
    """Video streaming route"""
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/api/status', methods=['GET'])
def get_status():
    """Get current system status"""
    remaining_time, time_display, _ = get_timer_info()
    
    return jsonify({
        'status': 'ALERT' if state['alert_triggered'] else ('AWAKE' if state['drowsiness_active'] else 'BREAK'),
        'ear': round(state['current_ear'], 3),
        'eye_closed_frames': state['frame_counter'],
        'max_frames': EYE_AR_CONSEC_FRAMES,
        'cooldown_remaining': max(0, int(state['alert_cooldown'] - (time.time() - state['last_alert_time']))),
        'face_detected': state['face_detected'],
        'face_x': state['face_x'],
        'face_y': state['face_y'],
        'move_left': state['move_left'],
        'move_right': state['move_right'],
        'centered': state['centered'],
        'eye_open': state['eye_open'],
        'fire': state['fire'],
        'study_mode': state['study_mode'],
        'timer_display': time_display,
        'timer_remaining': int(remaining_time),
        'timer_paused': state['timer_paused'],
        'drowsiness_active': state['drowsiness_active'],
        'esp32_connected': state['esp32_connected'],
        'servo_connected': state['servo_connected'],
        'system_running': state['system_running']
    })


@app.route('/api/start', methods=['POST'])
def start_system():
    """Start the drowsiness detection system"""
    if not state['system_running']:
        state['system_running'] = True
        threading.Thread(target=process_frame, daemon=True).start()
    return jsonify({'success': True, 'message': 'System started'})


@app.route('/api/stop', methods=['POST'])
def stop_system():
    """Stop the drowsiness detection system"""
    state['system_running'] = False
    state['study_timer_start'] = None
    state['timer_paused'] = False
    return jsonify({'success': True, 'message': 'System stopped'})


@app.route('/api/timer/start_study', methods=['POST'])
def start_study_timer():
    """Start study timer"""
    state['study_mode'] = 'STUDY'
    state['study_timer_start'] = time.time()
    state['timer_paused'] = False
    state['drowsiness_active'] = True
    return jsonify({'success': True, 'message': 'Study timer started'})


@app.route('/api/timer/start_break', methods=['POST'])
def start_break_timer():
    """Start break timer"""
    state['study_mode'] = 'BREAK'
    state['study_timer_start'] = time.time()
    state['timer_paused'] = False
    state['drowsiness_active'] = False
    state['frame_counter'] = 0
    return jsonify({'success': True, 'message': 'Break timer started'})


@app.route('/api/timer/pause', methods=['POST'])
def pause_timer():
    """Pause/resume timer"""
    if state['study_timer_start'] is not None:
        if not state['timer_paused']:
            # Pause timer - store elapsed time
            elapsed = time.time() - state['study_timer_start']
            state['paused_elapsed'] = elapsed
            state['timer_paused'] = True
        else:
            # Resume timer - adjust start time
            duration = STUDY_TIME if state['study_mode'] == "STUDY" else BREAK_TIME
            state['study_timer_start'] = time.time() - state['paused_elapsed']
            state['timer_paused'] = False
    return jsonify({'success': True, 'paused': state['timer_paused']})


@app.route('/api/timer/reset', methods=['POST'])
def reset_timer():
    """Reset current timer"""
    state['study_timer_start'] = time.time()
    state['timer_paused'] = False
    return jsonify({'success': True, 'message': 'Timer reset'})


@app.route('/api/alert/reset_cooldown', methods=['POST'])
def reset_cooldown():
    """Reset alert cooldown"""
    state['last_alert_time'] = 0
    return jsonify({'success': True, 'message': 'Cooldown reset'})


@app.route('/api/config', methods=['POST'])
def update_config():
    """Update configuration"""
    data = request.json
    
    if 'esp32_url' in data:
        global ESP32_CAM_URL
        ESP32_CAM_URL = data['esp32_url']
    
    if 'study_time' in data:
        global STUDY_TIME
        STUDY_TIME = data['study_time'] * 60
    
    if 'break_time' in data:
        global BREAK_TIME
        BREAK_TIME = data['break_time'] * 60
    
    if 'ear_threshold' in data:
        global EYE_AR_THRESH
        EYE_AR_THRESH = data['ear_threshold']
    
    if 'consec_frames' in data:
        global EYE_AR_CONSEC_FRAMES
        EYE_AR_CONSEC_FRAMES = data['consec_frames']
    
    return jsonify({'success': True, 'message': 'Configuration updated'})


if __name__ == '__main__':
    print("🎥 Drowsiness Detection System - Flask API")
    print("=" * 50)
    initialize_servo()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)