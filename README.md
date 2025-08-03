# Face Recognition & Tracking Suite

This repository contains scripts to record, edit, run, and test a face recognition and tracking system using OpenCV, face_recognition, and threading for async processing. It supports adding new unknown faces, managing known faces, and smoothly tracking multiple known faces.

---

## Scripts Overview

### 1. `record.py`
- Captures live video from webcam.
- Detects and recognizes faces asynchronously.
- Saves unknown faces when detected with high confidence (> 95%) into `unknown_faces/` folder for later cataloging.
- Shows recognized faces live with labels.

### 2. `edit.py`
- Opens all images in `unknown_faces/`.
- Allows you to assign names to unknown faces interactively.
- Moves named faces to `known_faces/` folder with the assigned name as filename.
- Adds the new face encodings and names to `known_faces.pkl`.
- If skipped, removes that face encoding from the dataset.
- Ensures no cached unknowns remain by cleaning up unknown faces folder.

### 3. `run.py`
- Loads known faces dataset (`known_faces.pkl`).
- Tracks multiple known faces using OpenCV trackers.
- Runs face recognition every ~20-30 seconds to confirm identities and refresh trackers.
- Stops tracking if identity drift is detected.
- Smooth and efficient tracking suitable for multiple known people.

### 4. `test.py`
- Simple webcam test script to verify camera feed and basic OpenCV setup.

---

## Setup & Requirements

### Dependencies

Create a virtual environment and install dependencies:

```bash
pip install -r requirements.txt
```

#### USB Device Passthrough (WSL Specific)
To pass your USB camera to WSL for direct device access:

List USB devices:

```bash
usbipd list
```
Attach the USB camera to your WSL distribution (replace BUSID and distro name):

```bash
usbipd attach --busid 1-4 --wsl ubuntu
```
## Usage
### 1. Test Camera
---
Run the simple camera test to verify your webcam works with OpenCV:

```bash
python test.py
```
Press q to exit.

### 2. Record Faces & Track
---
Run live face detection, recognition, and unknown face saving:

```bash
python record.py
```
### 3. Edit Unknown Faces
---
Assign names to unknown faces collected in unknown_faces/ folder:

```bash
python edit.py
```
Enter a name for each unknown face displayed.

Leave blank to skip.

Type exit to quit editing.

Named faces move to known_faces/.

Skipped faces are removed from dataset.

### 4. Run Tracker
---
Run the smooth multiple known faces tracker:

```bash
python run.py
```
## 📂 Folder Structure

```
Facescan/
|── known_faces.pkl      # Serialized known face encodings and names
├── known_faces/         # Folder to store named known face images
├── unknown_faces/       # Folder for saved unknown faces 
├── record.py
├── edit.py
├── run.py
├── test.py
├── requirements.txt
└── README.md
```

---

## 📌 Notes

- You can rerun `edit.py` at any time to continue labeling.
- Make sure `known_faces.pkl` and `known_faces/` are backed up if needed.
- Delete `known_faces.pkl` and rerun `record.py` to clear and reestablish known faces