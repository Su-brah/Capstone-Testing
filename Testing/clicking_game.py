import cv2
import mediapipe as mp
import numpy as np
import time
import csv
import os
import threading
import tkinter as tk
from tkinter import messagebox
import random
from fpdf import FPDF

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

# Game Configuration
GAME_DURATION = 60  # seconds (1 minute for testing)
GREEN_DURATION = 2.0  # seconds green stays on
TRIALS = 10  # number of trials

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

# --- 3. GAME CLASS ---
class ClickingGame:
    def __init__(self, root, csv_writer, stop_event):
        self.root = root
        self.csv_writer = csv_writer
        self.stop_event = stop_event
        self.canvas = tk.Canvas(root, bg='gray', width=800, height=600)
        self.canvas.pack(fill=tk.BOTH, expand=True)
        
        self.start_button = tk.Button(self.canvas, text="Start Game", command=self.start_game, font=("Arial", 24))
        self.canvas.create_window(400, 300, window=self.start_button)
        
        self.game_active = False
        self.current_color = 'gray'
        self.trial_start_time = 0
        self.reaction_times = []
        self.commission_errors = 0
        self.omission_errors = 0
        self.trial_count = 0
        
        self.canvas.bind("<Button-1>", self.on_click)
        
    def start_game(self):
        self.start_button.destroy()
        self.game_active = True
        self.start_time = time.time()
        self.next_trial()
        
    def next_trial(self):
        if self.trial_count >= TRIALS or time.time() - self.start_time > GAME_DURATION:
            self.end_game()
            return
        
        self.trial_count += 1
        self.is_green = random.choice([True, False])
        self.current_color = 'green' if self.is_green else 'red'
        self.canvas.config(bg=self.current_color)
        self.trial_start_time = time.time()
        self.clicked = False
        
        if self.is_green:
            self.root.after(int(GREEN_DURATION * 1000), self.check_omission)
        else:
            red_dur = random.uniform(1.0, 3.0)
            self.root.after(int(red_dur * 1000), self.next_trial)
            
    def on_click(self, event):
        if not self.game_active:
            return
        
        click_time = time.time()
        if self.is_green and not self.clicked:
            rt = click_time - self.trial_start_time
            self.reaction_times.append(rt)
            self.clicked = True
            self.csv_writer.writerow(['game_click', click_time, '', '', str(rt), '', '', '', ''])
            self.next_trial()
        elif not self.is_green:
            self.commission_errors += 1
            self.csv_writer.writerow(['game_click', click_time, '', '', 'commission', '', '', '', ''])
            
    def check_omission(self):
        if not self.clicked:
            self.omission_errors += 1
            self.csv_writer.writerow(['game_event', time.time(), '', '', 'omission', '', '', '', ''])
        self.next_trial()
        
    def end_game(self):
        # Read session_data.csv first
        data = []
        with open('session_data.csv', 'r') as f:
            reader = csv.reader(f)
            header = next(reader)
            for row in reader:
                data.append(row)
        
        # Extract game data
        game_clicks = [row for row in data if row[0] == 'game_click']
        game_events = [row for row in data if row[0] == 'game_event']
        
        self.reaction_times = [float(row[4]) for row in game_clicks if len(row) > 4 and row[4] not in ['', 'commission']]
        self.commission_errors = sum(1 for row in game_clicks if len(row) > 4 and 'commission' in row[4])
        self.omission_errors = len(game_events)
        
        # Extract MediaPipe data (exclude game events)
        mp_data = [row for row in data if row[0] == 'mediapipe']
        timestamps = [float(row[1]) for row in mp_data]
        pitches = [float(row[6]) for row in mp_data]
        yaws = [float(row[7]) for row in mp_data]
        blinks = [int(row[5]) for row in mp_data]
        
        # Attention Consistency: SD of reaction times
        if self.reaction_times:
            rt_sd = np.std(self.reaction_times)
            rt_mean = np.mean(self.reaction_times)
        else:
            rt_sd = 0
            rt_mean = 0
        
        # Postural Restlessness: Variance in Pitch and Yaw
        pitch_var = np.var(pitches) if pitches else 0
        yaw_var = np.var(yaws) if yaws else 0
        
        # Time-on-Task: Split into halves
        if timestamps:
            start_time = timestamps[0]
            end_time = timestamps[-1]
            mid_time = start_time + (end_time - start_time) / 2
            first_half_blinks = [b for t, b in zip(timestamps, blinks) if t < mid_time]
            second_half_blinks = [b for t, b in zip(timestamps, blinks) if t >= mid_time]
            first_blink_count = first_half_blinks[-1] - first_half_blinks[0] if first_half_blinks else 0
            second_blink_count = second_half_blinks[-1] - second_half_blinks[0] if second_half_blinks else 0
            duration_half = (end_time - start_time) / 2
            first_blink_rate = first_blink_count / duration_half if duration_half > 0 else 0
            second_blink_rate = second_blink_count / duration_half if duration_half > 0 else 0
        else:
            first_blink_rate = 0
            second_blink_rate = 0
        
        # Generate PDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt="ADHD Assessment Report", ln=True, align='C')
        pdf.ln(10)
        
        # Normal ranges (hypothetical)
        pdf.cell(200, 10, txt="Normal Ranges:", ln=True)
        pdf.cell(200, 10, txt="Reaction Time SD: < 0.3 s", ln=True)
        pdf.cell(200, 10, txt="Commission Errors: < 5", ln=True)
        pdf.cell(200, 10, txt="Omission Errors: < 3", ln=True)
        pdf.cell(200, 10, txt="Pitch Variance: < 100", ln=True)
        pdf.cell(200, 10, txt="Yaw Variance: < 100", ln=True)
        pdf.cell(200, 10, txt="Blink Rate Increase: < 20%", ln=True)
        pdf.ln(10)
        
        # Child's results
        pdf.cell(200, 10, txt="Child's Results:", ln=True)
        pdf.cell(200, 10, txt=f"Reaction Time SD: {rt_sd:.3f} s", ln=True)
        pdf.cell(200, 10, txt=f"Commission Errors: {self.commission_errors}", ln=True)
        pdf.cell(200, 10, txt=f"Omission Errors: {self.omission_errors}", ln=True)
        pdf.cell(200, 10, txt=f"Pitch Variance: {pitch_var:.2f}", ln=True)
        pdf.cell(200, 10, txt=f"Yaw Variance: {yaw_var:.2f}", ln=True)
        pdf.cell(200, 10, txt=f"First Half Blink Rate: {first_blink_rate:.2f}/s", ln=True)
        pdf.cell(200, 10, txt=f"Second Half Blink Rate: {second_blink_rate:.2f}/s", ln=True)
        
        pdf.output("assessment_report.pdf")
        
        # Show results in messagebox
        results = f"Reaction Time SD: {rt_sd:.3f} s\nCommission Errors: {self.commission_errors}\nOmission Errors: {self.omission_errors}\nPitch Var: {pitch_var:.2f}\nYaw Var: {yaw_var:.2f}\nReport saved as assessment_report.pdf"
        messagebox.showinfo("Results", results)
        self.stop_event.set()

# --- 4. MEDIA PIPE TRACKING THREAD ---
def mediapipe_tracking(csv_writer, stop_event):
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

    with FaceLandmarker.create_from_options(options) as landmarker:
        while not stop_event.is_set():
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
                csv_writer.writerow(['mediapipe', current_time_ns, round(left_ear, 3), round(right_ear, 3), round(avg_ear, 3), blink_counter, round(pitch, 2), round(yaw, 2), round(roll, 2)])
                
                # --- UI Overlay ---
                cv2.putText(display_frame, f"Blinks: {blink_counter}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                cv2.putText(display_frame, f"EAR: {avg_ear:.2f}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
                cv2.putText(display_frame, f"Pitch: {pitch:.1f}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(display_frame, f"Yaw: {yaw:.1f}", (10, 120), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
                cv2.putText(display_frame, f"Roll: {roll:.1f}", (10, 150), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)

            cv2.imshow('Clinical Marker Tracker', display_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                stop_event.set()
                break

    cap.release()
    cv2.destroyAllWindows()

# --- 5. MAIN ---
if __name__ == "__main__":
    csv_filename = os.path.join(os.getcwd(), 'session_data.csv')
    print(f"Logging data to: {csv_filename}")

    stop_event = threading.Event()
    
    with open(csv_filename, mode='w', newline='') as file:
        writer = csv.writer(file)
        # Write CSV Header
        writer.writerow(['Type', 'Timestamp', 'Left_EAR', 'Right_EAR', 'Avg_EAR', 'Total_Blinks', 'Pitch', 'Yaw', 'Roll'])
        
        # Start MediaPipe tracking in background
        tracking_thread = threading.Thread(target=mediapipe_tracking, args=(writer, stop_event))
        tracking_thread.start()
        
        # Start Game
        root = tk.Tk()
        root.title("Clicking Game")
        root.geometry("800x600")
        game = ClickingGame(root, writer, stop_event)
        root.mainloop()
        
        tracking_thread.join()