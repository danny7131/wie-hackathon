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
import json

# Flask app setup
app = Flask(__name__)
CORS(app)

# Configuration
EYE_AR_THRESH = 0.25  # Eye aspect ratio threshold for closed eyes
EYE_AR_CONSEC_FRAMES = 30  # Number of consecutive frames eyes must be closed
ESP32_CAM_URL = "http://172.16.234.127"  # Change to your ESP32-CAM IP
SERVO_PORT = '/dev/ttyUSB0'  # Adjust for your system
SERVO_BAUDRATE = 9600

# Timer Configuration
STUDY_TIME = 25 * 60  # Study time in seconds (default: 25 minutes)
BREAK_TIME = 5 * 60   # Break time in seconds (default: 5 minutes)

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
    'system_running': False
}

# Servo connection
servo_serial = None

# Initialize MediaPipe Face Mesh
mp_face_mesh = mp.solutions.face_mesh
face_mesh = mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# MediaPipe facial landmark indices for eyes
LEFT_EYE_INDICES = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_INDICES = [33, 160, 158, 133, 153, 144]

# Current frame for streaming
current_frame = None
frame_lock = threading.Lock()


def initialize_servo():
    """Initialize servo connection"""
    global servo_serial
    try:
        servo_serial = serial.Serial(SERVO_PORT, SERVO_BAUDRATE, timeout=1)
        time.sleep(2)
        state['servo_connected'] = True
        print("✓ Servo connection established")
    except Exception as e:
        print(f"Warning: Could not connect to servo controller: {e}")
        state['servo_connected'] = False


def get_esp32_frame(url, timeout=5):
    """Fetch frame from ESP32-CAM"""
    try:
        response = requests.get(url, timeout=timeout)
        if response.status_code == 200:
            img_array = np.asarray(bytearray(response.content), dtype=np.uint8)
            frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)
            state['esp32_connected'] = True
            return frame
        else:
            state['esp32_connected'] = False
            return None
    except requests.exceptions.RequestException:
        state['esp32_connected'] = False
        return None


def eye_aspect_ratio(eye_landmarks):
    """Calculate the eye aspect ratio (EAR) to detect eye closure"""
    A = dist.euclidean(eye_landmarks[1], eye_landmarks[5])
    B = dist.euclidean(eye_landmarks[2], eye_landmarks[4])
    C = dist.euclidean(eye_landmarks[0], eye_landmarks[3])
    ear = (A + B) / (2.0 * C)
    return ear


def get_eye_landmarks(landmarks, indices, frame_width, frame_height):
    """Extract eye landmark coordinates"""
    coords = []
    for idx in indices:
        landmark = landmarks[idx]
        x = int(landmark.x * frame_width)
        y = int(landmark.y * frame_height)
        coords.append([x, y])
    return np.array(coords)


def send_servo_command(command):
    """Send command to servo controller"""
    if servo_serial and servo_serial.is_open:
        try:
            servo_serial.write(f"{command}\n".encode())
        except Exception as e:
            print(f"Error sending servo command: {e}")


def trigger_water_gun():
    """Activate the water gun trigger mechanism"""
    print("🚨 Triggering water gun!")
    send_servo_command("TRIGGER")
    time.sleep(0.5)
    send_servo_command("RESET")


def track_face_with_servos(face_center_x, face_center_y, frame_width, frame_height):
    """Calculate and send servo positions to track face"""
    pan_angle = int(90 + ((face_center_x - frame_width / 2) / (frame_width / 2)) * 45)
    tilt_angle = int(90 - ((face_center_y - frame_height / 2) / (frame_height / 2)) * 45)
    
    pan_angle = max(60, min(120, pan_angle))
    tilt_angle = max(60, min(120, tilt_angle))
    
    send_servo_command(f"PAN:{pan_angle}")
    send_servo_command(f"TILT:{tilt_angle}")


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
    frame_skip_counter = 0
    
    while state['system_running']:
        frame = get_esp32_frame(ESP32_CAM_URL)
        
        if frame is None:
            time.sleep(0.1)
            continue
        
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
        
        if results.multi_face_landmarks:
            state['face_detected'] = True
            for face_landmarks in results.multi_face_landmarks:
                left_eye = get_eye_landmarks(
                    face_landmarks.landmark, LEFT_EYE_INDICES, frame_width, frame_height
                )
                right_eye = get_eye_landmarks(
                    face_landmarks.landmark, RIGHT_EYE_INDICES, frame_width, frame_height
                )
                
                left_ear = eye_aspect_ratio(left_eye)
                right_ear = eye_aspect_ratio(right_eye)
                ear = (left_ear + right_ear) / 2.0
                state['current_ear'] = ear
                
                nose_tip = face_landmarks.landmark[1]
                face_center_x = int(nose_tip.x * frame_width)
                face_center_y = int(nose_tip.y * frame_height)
                
                if frame_skip_counter % 5 == 0:
                    track_face_with_servos(face_center_x, face_center_y, frame_width, frame_height)
                
                frame_skip_counter += 1
                
                # Check if eyes are closed (only during study mode)
                if ear < EYE_AR_THRESH and state['drowsiness_active']:
                    state['frame_counter'] += 1
                    
                    if state['frame_counter'] >= EYE_AR_CONSEC_FRAMES:
                        current_time = time.time()
                        if current_time - state['last_alert_time'] > state['alert_cooldown']:
                            trigger_water_gun()
                            state['last_alert_time'] = current_time
                            state['alert_triggered'] = True
                elif state['drowsiness_active']:
                    state['frame_counter'] = max(0, state['frame_counter'] - 2)
                    state['alert_triggered'] = False
                else:
                    state['frame_counter'] = 0
                    state['alert_triggered'] = False
        else:
            state['face_detected'] = False
            state['frame_counter'] = 0
        
        # Store frame for streaming
        with frame_lock:
            current_frame = frame.copy()
        
        time.sleep(0.03)  # ~30 fps


def generate_frames():
    """Generate frames for video streaming"""
    while True:
        with frame_lock:
            if current_frame is None:
                continue
            frame = current_frame.copy()
        
        ret, buffer = cv2.imencode('.jpg', frame)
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
    
    return jsonify({'success': True, 'message': 'Configuration updated'})


if __name__ == '__main__':
    print("🎥 Drowsiness Detection System - Flask API")
    print("=" * 50)
    initialize_servo()
    app.run(host='0.0.0.0', port=5000, debug=False, threaded=True)