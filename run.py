import cv2
import face_recognition
import pickle
import os
import numpy as np
from scipy.spatial import distance

DATA_FILE = "known_faces.pkl"
if not os.path.exists(DATA_FILE):
    raise FileNotFoundError("known_faces.pkl not found.")
with open(DATA_FILE, "rb") as f:
    known_faces = pickle.load(f)

video = cv2.VideoCapture(0, cv2.CAP_V4L2)
video.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
video.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
video.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

RESIZE_SCALE = 0.25
MATCH_TOLERANCE = 0.45
DETECTION_INTERVAL = 30        # Detect every ~1 sec
VALIDATION_INTERVAL = 600      # Validate every ~20 sec
MAX_REID_FAILURES = 2
MAX_LOST_FRAMES = 15

trackers = {}  # tracker_id -> dict: tracker, box, name, encoding, lost, last_validation, reid_misses
next_tracker_id = 0
frame_count = 0

def iou(boxA, boxB):
    # Compute intersection-over-union of two boxes
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
    yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
    interArea = max(0, xB - xA) * max(0, yB - yA)
    boxAArea = boxA[2]*boxA[3]
    boxBArea = boxB[2]*boxB[3]
    iou = interArea / float(boxAArea + boxBArea - interArea)
    return iou

print("[INFO] Tracking known faces. Press 'q' to quit.")

while True:
    ret, frame = video.read()
    if not ret:
        break
    frame_count += 1

    to_remove = []

    # Update all trackers first
    for tid, data in trackers.items():
        success, box = data["tracker"].update(frame)
        if success:
            x, y, w, h = map(int, box)
            data["box"] = (x, y, w, h)
            data["lost"] = 0
        else:
            data["lost"] += 1
            if data["lost"] > MAX_LOST_FRAMES:
                print(f"[INFO] Lost tracking on {data['name']} (tracker {tid})")
                to_remove.append(tid)

    for tid in to_remove:
        del trackers[tid]

    # Run detection every DETECTION_INTERVAL frames
    if frame_count % DETECTION_INTERVAL == 0:
        rgb_small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (0, 0), fx=RESIZE_SCALE, fy=RESIZE_SCALE)
        face_locations = face_recognition.face_locations(rgb_small)
        face_encodings = face_recognition.face_encodings(rgb_small, face_locations)

        # For each detected face, try to match to known faces and existing trackers
        for encoding, loc in zip(face_encodings, face_locations):
            distances = face_recognition.face_distance(known_faces["encodings"], encoding)
            if len(distances) == 0 or min(distances) > MATCH_TOLERANCE:
                continue  # unknown or no match

            name = known_faces["names"][distances.argmin()]
            top, right, bottom, left = [int(c / RESIZE_SCALE) for c in loc]
            box = (left, top, right - left, bottom - top)

            # Check if this face overlaps significantly with an existing tracker (iou>0.5)
            matched_tracker_id = None
            for tid, data in trackers.items():
                if iou(box, data["box"]) > 0.5:
                    matched_tracker_id = tid
                    break

            # If no tracker overlaps, create new tracker for this face
            if matched_tracker_id is None:
                tracker = cv2.TrackerKCF_create()
                tracker.init(frame, box)
                trackers[next_tracker_id] = {
                    "tracker": tracker,
                    "box": box,
                    "name": name,
                    "encoding": encoding,
                    "lost": 0,
                    "last_validation": frame_count,
                    "reid_misses": 0,
                }
                print(f"[INFO] Started tracking {name} with tracker ID {next_tracker_id}")
                next_tracker_id += 1

    # Validate identity of tracked faces periodically
    for tid, data in list(trackers.items()):
        if (frame_count - data["last_validation"]) >= VALIDATION_INTERVAL:
            x, y, w, h = data["box"]
            face_crop = frame[y:y + h, x:x + w]
            if face_crop.size == 0:
                # Can't crop (out of frame)
                data["reid_misses"] += 1
                continue

            small_crop = cv2.resize(face_crop, (0, 0), fx=RESIZE_SCALE, fy=RESIZE_SCALE)
            encodings = face_recognition.face_encodings(small_crop)
            if not encodings:
                data["reid_misses"] += 1
            else:
                distances = face_recognition.face_distance(known_faces["encodings"], encodings[0])
                if known_faces["names"][distances.argmin()] == data["name"] and distances.min() < MATCH_TOLERANCE:
                    data["reid_misses"] = 0
                    data["last_validation"] = frame_count
                    print(f"[INFO] Revalidated {data['name']} (tracker {tid})")
                else:
                    data["reid_misses"] += 1
                    print(f"[WARN] Re-ID mismatch for {data['name']} (tracker {tid}), miss {data['reid_misses']}")

            if data["reid_misses"] >= MAX_REID_FAILURES:
                print(f"[INFO] Removing tracker {tid} for {data['name']} due to failed re-ID")
                del trackers[tid]

    # Draw boxes + names
    for data in trackers.values():
        x, y, w, h = data["box"]
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, data["name"], (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

    cv2.imshow("Known Faces Tracker", frame)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

video.release()
cv2.destroyAllWindows()
