# Real-Time Helmet and Triple Riding Detection (Simplified Demo)

This is a **simplified Python web application** inspired by the paper:

> "Real-Time Helmet and Triple Riding Detection System with Automated Email Notifications"

The app uses **Streamlit** as a web interface, **Ultralytics YOLOv8n** for object detection, **OpenCV** for video processing, and **smtplib** for sending **email alerts**. Violations (helmet and triple riding) are logged to a simple **CSV file** and corresponding frames are saved in an **`evidence/`** folder.

## Features

- **Streamlit web interface**
- Process **uploaded video** or **live webcam**
- Uses **YOLOv8n** (lightweight) for:
  - `person` detection
  - `motorcycle` detection
  - `helmet` detection (if your model includes this class)
- **Triple riding logic**:
  - If more than 2 persons and at least 1 motorcycle are detected → **Triple Riding** violation
- **Helmet violation logic**:
  - If at least 1 person but **no helmet** detected → **No Helmet** violation
- On each violation:
  - Capture frame as image inside `evidence/`
  - Append record into `violations.csv` with:
    - Timestamp
    - Violation type
    - Image filename
  - **Optional email alert** with:
    - Violation type
    - Timestamp
    - Attached evidence image

No database is used; everything is file-based and simple.

## Project Structure

helmet_violation_app/
│── app.py               # Streamlit entry point
│── detection.py         # YOLO detection + violation logic
│── email_alert.py       # Email sending helper
│── requirements.txt     # Python dependencies
│── violations.csv       # Auto-created log file (CSV)
│── evidence/            # Auto-created folder for violation images
│── README.md            # This file
│── yolov8n.pt           # YOLOv8n weights (downloaded separately)
