"""
backend_turret_with_trigger.py

Face-tracking wake-up turret backend (OpenCV + MediaPipe) with:
 - pan/tilt servo aiming
 - optional trigger-pull servo (pulls toy gun trigger via string/winch)
 - optional pump/solenoid fallback (direct water pulse)
 - Flask API for status and manual control

Configure hardware options below. The implementation uses hardware-abstraction so you can swap in:
 - PCA9685 / adafruit_servokit (recommended) OR
 - RPi.GPIO or mock controllers for desktop testing.

Dependencies:
 pip install opencv-python mediapipe numpy flask adafruit-circuitpython-servokit
 (RPi.GPIO and adafruit_pca9685 optional on Pi)

Run:
 python3 backend_turret_with_trigger.py
"""

import time
import threading
import math
from collections import deque

import cv2
import mediapipe as mp
import numpy as np
from flask import Flask, jsonify, request

# ====== CONFIG ======
CAM_INDEX = 0                 # camera index
FRAME_WIDTH = 640
FRAME_HEIGHT = 480
FPS = 20

# detection thresholds (tune)
EYE_CLOSED_EAR_THRESHOLD = 0.23
EYE_CLOSED_CONSEC_FRAMES = 8
POSTURE_TILT_THRESHOLD = 18.0
POSTURE_CONSEC_FRAMES = 40

# cooldowns and pulse durations
MIN_SECONDS_BETWEEN_PULSES = 20
WATER_PULSE_SECONDS = 0.25      # used only for direct pump mode

# tracking smoothing
TRACKING_SMOOTHING = 5

# pan/tilt ranges (degrees)
PAN_RANGE = (40, 140)
TILT_RANGE = (60, 120)

# Hardware control flags
USE_TRIGGER_SERVO = True       # If True, we pull toy trigger by servo+string. If False, we pulse pump.
USE_PCA9685 = False            # Set True if you have PCA9685 + adafruit_servokit installed
PUMP_GPIO_PIN = 18             # fallback pump GPIO (if using pump mode)
SERVO_POWER_SEPARATE = True    # ensure servo has separate supply (True recommended)

# Servo channels (for PCA9685 / ServoKit)
PCA_CHANNEL_PAN = 0
PCA_CHANNEL_TILT = 1
PCA_CHANNEL_TRIGGER = 2        # channel used to pull trigger

# Trigger servo geometry & motion (tune to your build)
TRIGGER_REST_ANGLE = 0        # servo angle when trigger is not pulled
TRIGGER_PULL_ANGLE = 55       # servo angle when trigger is pulled
TRIGGER_PULL_HOLD = 0.40      # seconds to hold pull before returning
TRIGGER_RETURN_DELAY = 0.25   # delay to let trigger spring return

# If you're using a winch/spool on the servo, configure radius in mm (for info/calibration)
TRIGGER_SPOOL_RADIUS_MM = 10.0

# MediaPipe indices (approx)
mp_face_mesh = mp.solutions.face_mesh
LEFT_EYE_LANDMARKS = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_LANDMARKS = [362, 385, 387, 263, 373, 380]

# ====== HARDWARE ABSTRACTION ======
# We'll implement a ServoController with pan/tilt/trigger methods. If the real hardware is unavailable,
# fallback to a mock controller that prints actions for testing on desktop.

class ServoControllerMock:
    def __init__(self):
        self.pan = (PAN_RANGE[0] + PAN_RANGE[1]) / 2
        self.tilt = (TILT_RANGE[0] + TILT_RANGE[1]) / 2
        self.trigger = TRIGGER_REST_ANGLE
        print("[ServoMock] initialized")

    def set_pan(self, angle):
        self.pan = float(np.clip(angle, *PAN_RANGE))
        print(f"[ServoMock] pan -> {self.pan:.1f}°")

    def set_tilt(self, angle):
        self.tilt = float(np.clip(angle, *TILT_RANGE))
        print(f"[ServoMock] tilt -> {self.tilt:.1f}°")

    def set_trigger(self, angle):
        self.trigger = float(angle)
        print(f"[ServoMock] trigger -> {self.trigger:.1f}°")

class TriggerPumpControllerMock:
    def __init__(self):
        self.state = False
    def pulse(self, seconds):
        print(f"[PumpMock] pump pulse for {seconds}s (mock)")
        time.sleep(seconds)

# Try to initialize a real PCA9685 / ServoKit controller if requested and available
ServoController = ServoControllerMock
PumpController = TriggerPumpControllerMock

if USE_PCA9685:
    try:
        from adafruit_servokit import ServoKit
        kit = ServoKit(channels=16)
        class PCA9685ServoController:
            def __init__(self):
                self.kit = kit
                # no extra calibration here; check your servo endpoints if needed
            def set_pan(self, angle):
                angle = float(np.clip(angle, *PAN_RANGE))
                self.kit.servo[PCA_CHANNEL_PAN].angle = angle
            def set_tilt(self, angle):
                angle = float(np.clip(angle, *TILT_RANGE))
                self.kit.servo[PCA_CHANNEL_TILT].angle = angle
            def set_trigger(self, angle):
                # allow angles beyond 0-180 only if your servo supports it; clip otherwise
                self.kit.servo[PCA_CHANNEL_TRIGGER].angle = float(angle)
        ServoController = PCA9685ServoController
        print("[Servo] PCA9685 ServoKit controller enabled")
    except Exception as e:
        print("Could not initialize adafruit_servokit; falling back to mock servo:", e)
        ServoController = ServoControllerMock

# Try to initialize real RPi GPIO pump control (only if pump mode is used)
try:
    import RPi.GPIO as GPIO
    class GPIOPumpController:
        def __init__(self, pin=PUMP_GPIO_PIN):
            self.pin = pin
            GPIO.setmode(GPIO.BCM)
            GPIO.setup(self.pin, GPIO.OUT)
            GPIO.output(self.pin, GPIO.LOW)
        def pulse(self, seconds):
            GPIO.output(self.pin, GPIO.HIGH)
            time.sleep(seconds)
            GPIO.output(self.pin, GPIO.LOW)
    PumpController = GPIOPumpController
    print("[Pump] RPi.GPIO pump controller enabled")
except Exception as e:
    # Keep mock pump
    print("RPi.GPIO pump not available; using mock pump. Error:", e)

# ====== UTILITY FUNCTIONS ======
def eye_aspect_ratio(eye_pts):
    A = np.linalg.norm(eye_pts[1] - eye_pts[5])
    B = np.linalg.norm(eye_pts[2] - eye_pts[4])
    C = np.linalg.norm(eye_pts[0] - eye_pts[3])
    if C == 0:
        return 0.0
    return (A + B) / (2.0 * C)

def compute_spooled_length_from_degrees(deg, radius_mm):
    """
    Convert servo rotation (degrees) to string length wrapped on spool radius.
    length (mm) = arc_length = (deg/360) * (2*pi*r)
    """
    return (deg / 360.0) * (2 * math.pi * radius_mm)

# ====== TURRET CONTROLLER ======
class TurretController:
    def __init__(self):
        # camera
        self.cap = cv2.VideoCapture(CAM_INDEX)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)

        # face mesh
        self.face_mesh = mp_face_mesh.FaceMesh(
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )

        # hardware
        self.servo = ServoController()
        self.pump = PumpController()

        # state
        self.running = False
        self.enabled = True
        self.eye_closed_counter = 0
        self.posture_counter = 0
        self.last_pulse_time = -9999
        self.centroid_history = deque(maxlen=TRACKING_SMOOTHING)
        self.status_lock = threading.Lock()
        self.last_error = None

        # initial servo centering
        try:
            self.servo.set_pan((PAN_RANGE[0] + PAN_RANGE[1]) / 2)
            self.servo.set_tilt((TILT_RANGE[0] + TILT[1]) / 2)  # safe fallback if attribute missing
        except Exception:
            # handle if servo object doesn't support those methods yet (mock defines them)
            pass

    def run(self):
        self.running = True
        try:
            while self.running:
                ret, frame = self.cap.read()
                if not ret:
                    time.sleep(0.05)
                    continue
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                results = self.face_mesh.process(rgb)

                if results.multi_face_landmarks and self.enabled:
                    landmarks = results.multi_face_landmarks[0].landmark

                    # EAR
                    left_pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in LEFT_EYE_LANDMARKS])
                    right_pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in RIGHT_EYE_LANDMARKS])
                    left_ear = eye_aspect_ratio(left_pts)
                    right_ear = eye_aspect_ratio(right_pts)
                    ear = (left_ear + right_ear) / 2.0

                    # simple pitch estimate (nose vs eye center), heuristic
                    nose_idx = 1
                    nose = np.array([landmarks[nose_idx].x * w, landmarks[nose_idx].y * h])
                    left_eye_center = np.mean([np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in LEFT_EYE_LANDMARKS], axis=0)
                    right_eye_center = np.mean([np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in RIGHT_EYE_LANDMARKS], axis=0)
                    eye_center = (left_eye_center + right_eye_center) / 2.0
                    dy = nose[1] - eye_center[1]
                    pitch = math.degrees(math.atan2(dy, w))

                    # centroid for tracking
                    idxs = [1, 33, 362, 199]
                    pts = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in idxs])
                    centroid = np.mean(pts, axis=0)
                    self.centroid_history.append(centroid)
                    smooth_centroid = np.mean(self.centroid_history, axis=0)

                    # map to pan/tilt
                    pan_angle = np.interp(smooth_centroid[0], [0, w], [PAN_RANGE[0], PAN_RANGE[1]])
                    tilt_angle = np.interp(smooth_centroid[1], [0, h], [TILT_RANGE[0], TILT_RANGE[1]])
                    try:
                        self.servo.set_pan(pan_angle)
                        self.servo.set_tilt(tilt_angle)
                    except Exception:
                        # servo might be mock or partially implemented
                        pass

                    # update counters
                    if ear < EYE_CLOSED_EAR_THRESHOLD:
                        self.eye_closed_counter += 1
                    else:
                        self.eye_closed_counter = 0

                    if abs(pitch) > POSTURE_TILT_THRESHOLD:
                        self.posture_counter += 1
                    else:
                        self.posture_counter = 0

                    # decide to trigger
                    now = time.time()
                    if (self.eye_closed_counter >= EYE_CLOSED_CONSEC_FRAMES or self.posture_counter >= POSTURE_CONSEC_FRAMES) and (now - self.last_pulse_time >= MIN_SECONDS_BETWEEN_PULSES):
                        reason = "eyes_closed" if self.eye_closed_counter >= EYE_CLOSED_CONSEC_FRAMES else "bad_posture"
                        self.last_pulse_time = now
                        # run activation in separate thread so main loop keeps running
                        threading.Thread(target=self._activate_water_sequence, args=(reason,), daemon=True).start()

                    # debug overlay
                    cv2.putText(frame, f"EAR:{ear:.2f} cnt:{self.eye_closed_counter}", (10,30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)
                    cv2.putText(frame, f"Pitch:{pitch:.1f} cnt:{self.posture_counter}", (10,60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0),2)
                    cv2.circle(frame, (int(smooth_centroid[0]), int(smooth_centroid[1])), 4, (0,0,255), -1)

                # show frame for debugging
                cv2.imshow("turret_debug", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        except Exception as e:
            with self.status_lock:
                self.last_error = str(e)
            print("Exception in controller loop:", e)
        finally:
            self.cap.release()
            cv2.destroyAllWindows()
            self.running = False

    def _activate_water_sequence(self, reason):
        """
        Centralized method that will perform either trigger-servo pull or pump pulse.
        This ensures coordinated action and consistent cooldown handling.
        """
        print(f"[Trigger] Activating water sequence due to: {reason}")
        try:
            if USE_TRIGGER_SERVO:
                # Pull the trigger via servo string/winch
                self.pull_trigger_servo()
                # If your toy gun needs a separate pump pulse, you can add a short delay then pulse pump here.
            else:
                # Pulse a direct pump/solenoid for WATER_PULSE_SECONDS
                self.pump.pulse(WATER_PULSE_SECONDS)
        except Exception as e:
            print("Error during activation:", e)

    def pull_trigger_servo(self):
        """
        Move the trigger servo to PULL_ANGLE, hold, then return to REST_ANGLE.
        Prints spool length moved (useful if you used a spool and want to calibrate).
        """
        try:
            # compute spooled length for info
            degrees_moved = abs(TRIGGER_PULL_ANGLE - TRIGGER_REST_ANGLE)
            spooled_mm = compute_spooled_length_from_degrees(degrees_moved, TRIGGER_SPOOL_RADIUS_MM)
            print(f"[Trigger] Pulling trigger: degrees={degrees_moved}°, approx_spooled={spooled_mm:.2f} mm")

            # Move to pull angle
            self.servo.set_trigger(TRIGGER_PULL_ANGLE)
            time.sleep(TRIGGER_PULL_HOLD)

            # return to rest (string return spring should restore trigger; we still move the servo back)
            self.servo.set_trigger(TRIGGER_REST_ANGLE)
            time.sleep(TRIGGER_RETURN_DELAY)

            print("[Trigger] Completed trigger pull cycle")
        except Exception as e:
            print("Exception in pull_trigger_servo:", e)

    def stop(self):
        self.running = False

# ====== FLASK API ======
app = Flask(__name__)
controller = TurretController()

@app.route("/status", methods=["GET"])
def status():
    with controller.status_lock:
        s = {
            "enabled": controller.enabled,
            "running": controller.running,
            "last_pulse_time": controller.last_pulse_time,
            "last_error": controller.last_error,
            "use_trigger_servo": USE_TRIGGER_SERVO
        }
    return jsonify(s)

@app.route("/enable", methods=["POST"])
def enable():
    controller.enabled = True
    return jsonify({"enabled": True})

@app.route("/disable", methods=["POST"])
def disable():
    controller.enabled = False
    return jsonify({"enabled": False})

@app.route("/manual_pull", methods=["POST"])
def manual_pull():
    now = time.time()
    if now - controller.last_pulse_time < MIN_SECONDS_BETWEEN_PULSES:
        return jsonify({"ok": False, "reason": "cooldown"}), 409
    controller.last_pulse_time = now
    threading.Thread(target=controller._activate_water_sequence, args=("manual",), daemon=True).start()
    return jsonify({"ok": True})

def start_flask():
    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)

# ====== ENTRY POINT ======
if __name__ == "__main__":
    # Start turret loop
    t = threading.Thread(target=controller.run, daemon=True)
    t.start()
    print("Turret controller started. Flask API on port 5000.")
    start_flask()
