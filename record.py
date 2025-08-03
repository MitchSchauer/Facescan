import cv2
import face_recognition
import pickle
import os
import threading
import time
import numpy as np

# === Config ===
FRAME_RESIZE_SCALE = 0.25
MATCH_TOLERANCE = 0.45
SAVE_THRESHOLD = 0.30  # distance threshold for "high confidence" unknown (lower is better)
RECOGNITION_INTERVAL = 1.0  # seconds
DATA_FILE = "known_faces.pkl"
UNKNOWN_FACE_DIR = "unknown_faces"

os.makedirs(UNKNOWN_FACE_DIR, exist_ok=True)

# === Load known faces ===
if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {"encodings": [], "names": []}

# Shared state between threads
recognized_faces = []  # [(name, (top, right, bottom, left), saved_flag, save_label_frames_left)]
frame_lock = threading.Lock()
latest_frame = None

# Store unknown faces seen but not named yet (list of dict: {'encoding': ..., 'image_saved': bool})
unknown_faces_buffer = []

SAVE_LABEL_DURATION = 15  # frames to show "Frame Saved"

def is_encoding_similar(enc1, enc2, threshold=0.4):
    dist = np.linalg.norm(enc1 - enc2)
    return dist < threshold

def save_cropped_face(frame, location, person_id):
    top, right, bottom, left = location
    face_img = frame[top:bottom, left:right]
    filename = os.path.join(UNKNOWN_FACE_DIR, f"{person_id}.jpg")
    cv2.imwrite(filename, face_img)

def recognize_faces():
    global latest_frame, recognized_faces, unknown_faces_buffer
    person_counter = len(known_faces["names"]) + 1

    while True:
        time.sleep(RECOGNITION_INTERVAL)
        with frame_lock:
            if latest_frame is None:
                continue
            frame = latest_frame.copy()
            small_frame = cv2.resize(frame, (0, 0), fx=FRAME_RESIZE_SCALE, fy=FRAME_RESIZE_SCALE)
            rgb_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2RGB)

        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        new_recognized = []
        for encoding, loc in zip(face_encodings, face_locations):
            # Rescale location for original frame
            scaled_loc = [int(v / FRAME_RESIZE_SCALE) for v in loc]
            top, right, bottom, left = scaled_loc

            name = "Unknown"
            save_label = False
            save_label_frames_left = 0

            # Try match known faces
            distances = face_recognition.face_distance(known_faces["encodings"], encoding)
            if len(distances) > 0 and distances.min() < MATCH_TOLERANCE:
                name = known_faces["names"][distances.argmin()]
            else:
                # Unknown face - check if similar to any already saved unknown face
                matched_unknown = None
                for uface in unknown_faces_buffer:
                    if is_encoding_similar(uface["encoding"], encoding, threshold=0.4):
                        matched_unknown = uface
                        break

                if matched_unknown:
                    name = "Unknown"
                    # If already saved an image for this unknown face, don't save again
                    if not matched_unknown["image_saved"]:
                        save_cropped_face(frame, scaled_loc, f"unknown_{len(unknown_faces_buffer)}")
                        matched_unknown["image_saved"] = True
                        save_label = True
                        save_label_frames_left = SAVE_LABEL_DURATION
                else:
                    # New unknown face, add to buffer and save image
                    unknown_faces_buffer.append({
                        "encoding": encoding,
                        "image_saved": True
                    })
                    save_cropped_face(frame, scaled_loc, f"unknown_{len(unknown_faces_buffer)}")
                    save_label = True
                    save_label_frames_left = SAVE_LABEL_DURATION
                    name = "Unknown"

            new_recognized.append((name, scaled_loc, save_label, save_label_frames_left))

        # Reduce save label timer per frame, keep track
        for i in range(len(new_recognized)):
            name, loc, save_label, frames_left = new_recognized[i]
            if frames_left > 0:
                frames_left -= 1
            new_recognized[i] = (name, loc, frames_left > 0, frames_left)

        with frame_lock:
            recognized_faces = new_recognized

# === Start recognition thread ===
threading.Thread(target=recognize_faces, daemon=True).start()

# === Start camera and UI loop ===
video = cv2.VideoCapture(0, cv2.CAP_V4L2)
video.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

print("[INFO] Running. Press 'q' to quit.")

while True:
    ret, frame = video.read()
    if not ret:
        break

    with frame_lock:
        latest_frame = frame.copy()
        faces_to_draw = recognized_faces.copy()

    for name, (top, right, bottom, left), save_label, _ in faces_to_draw:
        cv2.rectangle(frame, (left, top), (right, bottom), (0, 255, 0), 2)

        label = name
        if save_label:
            label += " - Frame saved"

        cv2.putText(frame, label, (left, top - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Async Face Tracker with Save", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
