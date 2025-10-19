import cv2
import numpy as np
import mediapipe as mp
import serial
import serial.tools.list_ports as lp
import time
from numpy.ma.core import true_divide


mp_face_mesh = mp.solutions.face_mesh
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles
# ---- EAR helpers (define BEFORE use) ----
LEFT_EYE  = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [263, 387, 385, 362, 380, 373]


PORT = "COM7"   # change or remove hint
BAUD = 115200

shootThres = 15
counter = 0
left = 0
right = 0
centered = 1
eyeOpen = True
fire = 0
y_px = 0

console = serial.Serial(PORT, BAUD, timeout=1)
time.sleep(0.5)

def sendInfo(s: str):
    console.write(s.encode("utf-8"))





def _ear_from_landmarks(landmarks, idxs):
    """Compute Eye Aspect Ratio (EAR) for a 6-point eye."""
    pts = np.array([(landmarks[i].x, landmarks[i].y) for i in idxs], dtype=np.float32)
    v1 = np.linalg.norm(pts[1] - pts[5])   # vertical pair 1
    v2 = np.linalg.norm(pts[2] - pts[4])   # vertical pair 2
    h  = np.linalg.norm(pts[0] - pts[3])   # horizontal pair

    return 0.0 if h == 0 else (v1 + v2) / (2.0 * h)

def is_eye_open(face_mesh_result, open_threshold=0.25, eye="avg"):
    """
    Return True if the chosen eye is open using EAR.
    face_mesh_result: output of FaceMesh.process(...)
    """
    if not face_mesh_result or not face_mesh_result.multi_face_landmarks:
        return False
    lm = face_mesh_result.multi_face_landmarks[0].landmark
    L = _ear_from_landmarks(lm, LEFT_EYE)
    R = _ear_from_landmarks(lm, RIGHT_EYE)
    ear = L if eye == "left" else R if eye == "right" else 0.5*(L+R)
    if(ear>=open_threshold):
        eyeOpen = True
    else:
        eyeOpen = False
    return ear >= open_threshold

# ---- main ----
URL = "http://192.168.4.1:81/stream"  # exact path that worked in browser
cap = cv2.VideoCapture(URL, cv2.CAP_FFMPEG)  # replace with your IP
if not cap.isOpened():
    raise RuntimeError("camera not found")

with mp_face_mesh.FaceMesh(
    max_num_faces=1,
    refine_landmarks=True,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
) as fm:

    tess_spec = mp_style.get_default_face_mesh_tesselation_style()
    iris_spec = mp_draw.DrawingSpec(thickness=2, circle_radius=1)

    while True:
        ok, frame = cap.read()
        if not ok:
            continue

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = fm.process(rgb)

        if res.multi_face_landmarks:
            pts = res.multi_face_landmarks[0].landmark
            faceCentre = pts[4]
            H, W = frame.shape[:2]
            x_px = int(round(faceCentre.x * W))
            y_px = int(round(faceCentre.y * H))


            cv2.circle(frame, (x_px, y_px), 5, (0, 255, 255), -1)
            if x_px > 340:
                # print("move right")
                right = 1
                left = 0
                Centered = 0
            if x_px < 300:
                left = 1
                right = 0
                centered = 0
                # print("move left")

            if x_px < 340 and x_px >300:
                centered = 1
                right = 0
                left = 0


            for lm in res.multi_face_landmarks:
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
        if is_eye_open(res, open_threshold=0.25, eye="avg"):
            eyeOpen = True
        else:
            eyeOpen = False

        if(eyeOpen==False):
            counter += 1
        else:
            counter = 0
            fire = 0


        if(counter>=shootThres):
            fire = 1
        else:
            fire = 0


        vertCoord = y_px
        output = str(vertCoord) + ","+str(left)+","+str(right)+","+str(centered)+"," + str(fire)+","
        sendInfo(output)
        print(output)
        print("eye open: " + str(eyeOpen) )
        print("counter: " + str(counter) )
        cv2.imshow("Face Mesh", frame)
        print("Eye opened" if is_eye_open(res, open_threshold=0.25, eye="avg") else "Eye closed")

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
cv2.destroyAllWindows()
