import cv2
import mediapipe as mp
import time
import json
import os
from tkinter import Tk, Canvas, messagebox, Toplevel, Label, Scale, Button
import threading

# Load config for editable interval with predefined options (default 10 minutes)
CONFIG_FILE = 'config.json'
if not os.path.exists(CONFIG_FILE):
    with open(CONFIG_FILE, 'w') as f:
        json.dump({'reminder_interval_minutes': 10}, f)

# Predefined interval options in minutes
INTERVAL_OPTIONS = [1, 2, 3, 4, 5, 10, 20, 30, 40, 50, 60]

def load_config():
    with open(CONFIG_FILE, 'r') as f:
        config = json.load(f)
    interval = config['reminder_interval_minutes']
    # Validate interval is in predefined options
    if interval not in INTERVAL_OPTIONS:
        interval = 10  # Default if out of range
    return interval

REMINDER_INTERVAL = load_config() * 60  # Convert to seconds

# MediaPipe setup for pose detection
mp_pose = mp.solutions.pose
pose = mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5)

# Tkinter window for circular, movable watermark
root = Tk()
root.attributes("-topmost", True)  # Always on top
root.geometry("60x60+10+10")  # Smaller window (60x60 pixels)
root.overrideredirect(True)  # No title bar
root.attributes("-alpha", 0.3)  # Semi-transparent initially (white circle visible)

# Canvas for drawing the circle
canvas = Canvas(root, width=60, height=60, bg='white', highlightthickness=0)
canvas.pack()

# Variables for dragging
drag_data = {"x": 0, "y": 0}

def start_drag(event):
    drag_data["x"] = event.x
    drag_data["y"] = event.y

def do_drag(event):
    x = root.winfo_x() + event.x - drag_data["x"]
    y = root.winfo_y() + event.y - drag_data["y"]
    root.geometry(f"+{x}+{y}")

# Bind mouse events for dragging and clicking
canvas.bind("<ButtonPress-1>", start_drag)
canvas.bind("<B1-Motion>", do_drag)

# Global variables for tracking stats
bad_posture_start = None
last_reminder = time.time()
last_posture = "good"
start_time = time.time()
test_mode = False  # For forced testing

cap = cv2.VideoCapture(0)  # Webcam

def detect_posture(keypoints):
    if not keypoints:
        return "good"
    
    # Extract key points (MediaPipe indices)
    left_shoulder = keypoints[mp_pose.PoseLandmark.LEFT_SHOULDER]
    right_shoulder = keypoints[mp_pose.PoseLandmark.RIGHT_SHOULDER]
    left_ear = keypoints[mp_pose.PoseLandmark.LEFT_EAR]
    right_ear = keypoints[mp_pose.PoseLandmark.RIGHT_EAR]
    
    # Normalize coordinates
    shoulder_mid_y = (left_shoulder.y + right_shoulder.y) / 2
    shoulder_mid_x = (left_shoulder.x + right_shoulder.x) / 2
    ear_mid_y = (left_ear.y + right_ear.y) / 2
    ear_mid_x = (left_ear.x + right_ear.x) / 2
    
    # Tech neck: Head forward (ear x further from shoulder x)
    head_shoulder_distance = abs(ear_mid_x - shoulder_mid_x)
    if head_shoulder_distance > 0.22:  # Extreme forward head only
        return "tech_neck"
    
    # Slouching: Neck Compression 
    # Detects when the head "sinks" into the shoulders vertically
    neck_compression = abs(shoulder_mid_y - ear_mid_y)
    if neck_compression < 0.24: 
        return "slouching"
    
    return "good"

def update_popup(posture_status, issue=""):
    canvas.delete("all")  # Clear previous drawing
    if posture_status == "good":
        root.attributes("-alpha", 0.3)  # Semi-transparent white
        canvas.create_rectangle(0, 0, 60, 60, fill="white", outline="white")
    else:
        root.attributes("-alpha", 0.9)  # Visible when bad
        # Draw dark red full box (rectangle) only
        canvas.create_rectangle(0, 0, 60, 60, fill="#8B0000", outline="#8B0000")

def show_stats():
    global REMINDER_INTERVAL, last_reminder
    current_interval = REMINDER_INTERVAL // 60
    current_index = INTERVAL_OPTIONS.index(current_interval) if current_interval in INTERVAL_OPTIONS else 5
    
    # Custom black dialog with white border
    dialog = Toplevel(root)
    dialog.title("Posture Stats")
    dialog.geometry("350x220")
    dialog.configure(bg='black')
    dialog.attributes("-topmost", True)
    
    # White border effect (using a frame)
    border_frame = Label(dialog, bg='white', width=2)
    border_frame.pack(fill="both", expand=True, padx=2, pady=2)
    
    inner_frame = Label(border_frame, bg='black')
    inner_frame.pack(fill="both", expand=True, padx=2, pady=2)
    
    Label(inner_frame, text=f"Current Reminder Interval: {current_interval} min", bg='black', fg='white').pack(pady=5)
    
    # Slider for editing interval
    scale = Scale(inner_frame, from_=0, to=len(INTERVAL_OPTIONS)-1, orient="horizontal", bg='black', fg='white', 
                  label="Drag to Edit Interval (1-60 min)", troughcolor='gray')
    scale.set(current_index)
    scale.pack(pady=10)
    
    # Label to show selected value
    value_label = Label(inner_frame, text=f"Selected: {INTERVAL_OPTIONS[current_index]} min", bg='black', fg='yellow')
    value_label.pack(pady=5)
    
    def update_label():
        value_label.config(text=f"Selected: {INTERVAL_OPTIONS[scale.get()]} min")
    
    scale.config(command=lambda x: update_label())
    
    def save_interval():
        global REMINDER_INTERVAL, last_reminder
        new_index = scale.get()
        new_interval = INTERVAL_OPTIONS[new_index]
        with open(CONFIG_FILE, 'w') as f:
            json.dump({'reminder_interval_minutes': new_interval}, f)
        REMINDER_INTERVAL = new_interval * 60
        last_reminder = time.time()  # Reset timer so reminder starts fresh
        messagebox.showinfo("Updated", f"Reminder interval set to {new_interval} minutes.")
        dialog.destroy()
    
    Button(inner_frame, text="Save", command=save_interval, bg='gray', fg='white').pack(pady=5)

# Bind click to show stats (even on transparent circle)
canvas.bind("<Button-1>", lambda e: show_stats())

def main_loop():
    global bad_posture_start, last_reminder, last_posture, test_mode
    while True:
        ret, frame = cap.read()
        if not ret:
            continue
        
        # Process frame with MediaPipe (temporary keypoints only)
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(rgb_frame)
        
        posture = "good"
        issue = ""
        if results.pose_landmarks:
            keypoints = results.pose_landmarks.landmark
            posture = detect_posture(keypoints)
            if posture == "tech_neck":
                issue = "Tech Neck"
            elif posture == "slouching":
                issue = "Slouching"
        
        # Forced test mode
        if test_mode:
            posture = "tech_neck"
            issue = "Test Mode"
            if time.time() - test_start > 10:
                test_mode = False
        
        # Debug print
        if results.pose_landmarks:
            ear_mid_y = (keypoints[mp_pose.PoseLandmark.LEFT_EAR].y + keypoints[mp_pose.PoseLandmark.RIGHT_EAR].y) / 2
            ear_mid_x = (keypoints[mp_pose.PoseLandmark.LEFT_EAR].x + keypoints[mp_pose.PoseLandmark.RIGHT_EAR].x) / 2
            shoulder_mid_y = (keypoints[mp_pose.PoseLandmark.LEFT_SHOULDER].y + keypoints[mp_pose.PoseLandmark.RIGHT_SHOULDER].y) / 2
            shoulder_mid_x = (keypoints[mp_pose.PoseLandmark.LEFT_SHOULDER].x + keypoints[mp_pose.PoseLandmark.RIGHT_SHOULDER].x) / 2
            head_distance = abs(ear_mid_x - shoulder_mid_x)
            print(f"Posture: {posture} | Head-Shoulder Dist: {head_distance:.3f} | Shoulder Y: {shoulder_mid_y:.3f}")
        else:
            print(f"Posture: {posture}, No keypoints detected")
        
        # Track bad posture duration for alert
        if posture != "good":
            if bad_posture_start is None:
                bad_posture_start = time.time()
                print(f"Bad posture started: {issue}")
            elif time.time() - bad_posture_start > 3:  # 3 seconds of bad posture
                update_popup("bad", issue)
                print(f"Bad posture alert triggered after 3 seconds: {issue}")
                bad_posture_start = time.time()  # Reset timer to avoid repeated alerts
        else:
            if bad_posture_start is not None:
                print("Posture corrected - back to good")
            bad_posture_start = None
            update_popup("good")
        
        # Reminder
        if time.time() - last_reminder > REMINDER_INTERVAL:
            messagebox.showinfo("Posture Reminder", "Time to sit correctly!")
            last_reminder = time.time()
        
        time.sleep(1)  # Check every second

# Thread for main loop
threading.Thread(target=main_loop, daemon=True).start()

# Simple input thread for test mode (type "test" in terminal)
def input_thread():
    global test_mode, test_start
    while True:
        cmd = input()
        if cmd == "test":
            test_mode = True
            test_start = time.time()
            print("Test mode activated for 10 seconds.")

threading.Thread(target=input_thread, daemon=True).start()

root.mainloop()

# Cleanup
cap.release()
cv2.destroyAllWindows()