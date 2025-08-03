import cv2
import face_recognition
import pickle
import os
import numpy as np

DATA_FILE = "known_faces.pkl"
UNKNOWN_FACE_DIR = "unknown_faces"
KNOWN_FACE_DIR = "known_faces"
os.makedirs(KNOWN_FACE_DIR, exist_ok=True)

if os.path.exists(DATA_FILE):
    with open(DATA_FILE, "rb") as f:
        known_faces = pickle.load(f)
else:
    known_faces = {"encodings": [], "names": []}

unknown_files = [f for f in os.listdir(UNKNOWN_FACE_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
unknown_files.sort()

print(f"[INFO] {len(unknown_files)} unknown faces to label.")

window_name = "Unknown Face - Enter name or leave blank to skip"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)  # Create window once, resizable

for filename in unknown_files:
    filepath = os.path.join(UNKNOWN_FACE_DIR, filename)
    image = cv2.imread(filepath)

    if image is None:
        print(f"[WARN] Could not read {filepath}, skipping.")
        continue

    # Resize image if too big for display (optional, for neatness)
    max_dim = 600
    height, width = image.shape[:2]
    if max(height, width) > max_dim:
        scale = max_dim / max(height, width)
        image = cv2.resize(image, (int(width * scale), int(height * scale)))

    rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    locations = face_recognition.face_locations(rgb_image)
    encodings = face_recognition.face_encodings(rgb_image, locations)

    if len(encodings) == 0:
        print(f"[WARN] No face found in {filename}, deleting.")
        os.remove(filepath)
        continue

    face_encoding = encodings[0]

    # Show image in the window
    cv2.imshow(window_name, image)
    cv2.waitKey(1)  # force window to update

    print(f"File: {filename}")
    print("Enter name for this face (or leave empty to skip, type 'exit' to quit):")
    name = input("> ").strip()

    # Clear the window by showing a blank image before next iteration
    blank = 255 * np.ones_like(image)  # white blank image same size
    cv2.imshow(window_name, blank)
    cv2.waitKey(1)

    if name.lower() == "exit":
        break

    if name == "":
        # Skip: remove encoding if exists and delete file
        try:
            idx = next(i for i, enc in enumerate(known_faces["encodings"]) if np.allclose(enc, face_encoding, atol=1e-5))
            known_faces["encodings"].pop(idx)
            known_faces["names"].pop(idx)
            with open(DATA_FILE, "wb") as f:
                pickle.dump(known_faces, f)
            print(f"[INFO] Removed previously saved face data at index {idx}.")
        except StopIteration:
            pass

        os.remove(filepath)
        print(f"[INFO] Skipped and deleted {filename}.")
        continue

    # Add known face and move file
    known_faces["encodings"].append(face_encoding)
    known_faces["names"].append(name)
    with open(DATA_FILE, "wb") as f:
        pickle.dump(known_faces, f)
    print(f"[INFO] Added {name} to known faces.")

    # Move and rename the file
    safe_name = name.replace(' ', '_')
    new_filename = f"{safe_name}_{len(known_faces['names'])}.jpg"
    new_path = os.path.join(KNOWN_FACE_DIR, new_filename)
    os.rename(filepath, new_path)
    print(f"[INFO] Moved {filename} to {new_path}.")

cv2.destroyAllWindows()
print("[INFO] Cataloging complete.")
