import cv2
import mediapipe as mp
import numpy as np
import time
import csv
import os

# --- 1. CONFIGURATION & THRESHOLDS ---
EAR_THRESHOLD = 0.20  # If EAR drops below this, eye is considered closed
EAR_CONSECUTIVE_FRAMES = 2  # Eye must be closed for this many frames to count as a blink

# MediaPipe Eye Landmark Indices
LEFT_EYE_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_INDICES = [362, 385, 387, 263, 373, 380]

# Landmarks for Head Pose (Nose tip, Chin, Left Eye, Right Eye, Left Mouth, Right Mouth)
POSE_INDICES = [1, 152, 33, 263, 61, 291]

# Generic 3D Face Model (Used for the PnP Solver)
FACE_3D = np.array([
    [0.0, 0.0, 0.0],            # Nose tip
    [0.0, -330.0, -65.0],       # Chin
    [-225.0, 170.0, -135.0],    # Left eye corner
    [225.0, 170.0, -135.0],     # Right eye corner
    [-150.0, -150.0, -125.0],   # Left Mouth corner
    [150.0, -150.0, -125.0]     # Right mouth corner
], dtype=np.float64)

# --- 2. HELPER FUNCTIONS ---
def calculate_ear(landmarks, indices, w, h):
    """Calculates the Eye Aspect Ratio (EAR)."""
    # Extract pixel coordinates for the eye landmarks
    pts = [np.array([landmarks[i].x * w, landmarks[i].y * h]) for i in indices]
    
    # Compute Euclidean distances between vertical eye landmarks
    dist_v1 = np.linalg.norm(pts[1] - pts[5])
    dist_v2 = np.linalg.norm(pts[2] - pts[4])
    # Compute Euclidean distance between horizontal eye landmarks
    dist_h = np.linalg.norm(pts[0] - pts[3])
    
    # EAR Formula
    ear = (dist_v1 + dist_v2) / (2.0 * dist_h)
    return ear

def get_head_pose(landmarks, w, h):
    """Calculates Pitch, Yaw, and Roll using solvePnP."""
    # Extract 2D image points for the specific pose landmarks
    face_2d = np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in POSE_INDICES], dtype=np.float64)
    
    # Camera internals (Assuming standard webcam/PiCamera parameters)
    focal_length = 1 * w
    cam_matrix = np.array([[focal_length, 0, h / 2], [0, focal_length, w / 2], [0, 0, 1]])
    dist_matrix = np.zeros((4, 1), dtype=np.float64)
    
    # Solve PnP
    success, rot_vec, trans_vec = cv2.solvePnP(FACE_3D, face_2d, cam_matrix, dist_matrix)
    
    # Get rotational matrix and Euler angles
    rot_mat, _ = cv2.Rodrigues(rot_vec)
    angles, _, _, _, _, _ = cv2.RQDecomp3x3(rot_mat)
    
    pitch = angles[0] * 360 # Up/Down
    yaw = angles[1] * 360   # Left/Right
    roll = angles[2] * 360  # Tilt
    
    return pitch, yaw, roll

# --- 3. INITIALIZATION ---
# Setup CSV Logging
csv_filename = os.path.join(os.getcwd(), 'session_data.csv')
print(f"Logging data to: {csv_filename}")

# State variables for Blink Logic
blink_counter = 0
eye_closed_frames = 0

# Setup MediaPipe Tasks API
BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path='face_landmarker.task'),
    running_mode=mp.tasks.vision.RunningMode.IMAGE,
    num_faces=1
)

cap = cv2.VideoCapture(0)

# --- 4. MAIN LOOP ---
with open(csv_filename, mode='w', newline='') as file:
    writer = csv.writer(file)
    # Write CSV Header
    writer.writerow(['Timestamp_ns', 'Left_EAR', 'Right_EAR', 'Avg_EAR', 'Total_Blinks', 'Pitch', 'Yaw', 'Roll'])
    
    with FaceLandmarker.create_from_options(options) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret: break
            
            frame = cv2.flip(frame, 1)
            h, w, _ = frame.shape
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            
            result = landmarker.detect(mp_image)
            
            display_frame = frame.copy()
            
            if result.face_landmarks:
                landmarks = result.face_landmarks[0]
                
                # Calculate EAR
                left_ear = calculate_ear(landmarks, LEFT_EYE_INDICES, w, h)
                right_ear = calculate_ear(landmarks, RIGHT_EYE_INDICES, w, h)
                avg_ear = (left_ear + right_ear) / 2.0
                
                # Blink State Machine
                if avg_ear < EAR_THRESHOLD:
                    eye_closed_frames += 1
                else:
                    if eye_closed_frames >= EAR_CONSECUTIVE_FRAMES:
                        blink_counter += 1 # Register a blink when eyes open again
                    eye_closed_frames = 0
                
                # Calculate Head Pose
                pitch, yaw, roll = get_head_pose(landmarks, w, h)
                
                # Log to CSV
                current_time_ns = time.time_ns()
                writer.writerow([current_time_ns, round(left_ear, 3), round(right_ear, 3), round(avg_ear, 3), blink_counter, round(pitch, 2), round(yaw, 2), round(roll, 2)])
                file.flush() # Force write to disk instantly (Crash safety)

                # --- UI Overlay ---
                cv2.putText(display_frame, f"Blinks: {blink_counter}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_frame, f"EAR: {avg_ear:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(display_frame, f"Pitch: {pitch:.1f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(display_frame, f"Yaw: {yaw:.1f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(display_frame, f"Roll: {roll:.1f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            cv2.imshow('Clinical Marker Tracker', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

cap.release()
cv2.destroyAllWindows()