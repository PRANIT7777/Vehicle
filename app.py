import os
import csv
import cv2
from datetime import datetime
import tempfile

import streamlit as st
from ultralytics import YOLO

from email_alert import send_email_alert


# ---------- Detection logic (inlined to avoid import issues) ----------
def detect_violations(frame_bgr, model, person_label="person", motorcycle_label="motorcycle",
                      helmet_label="helmet", conf_threshold=0.4):
    """Run YOLO on frame, detect persons/motorcycles/helmets, return annotated frame and violations."""
    results = model(frame_bgr, verbose=False)[0]
    names = results.names
    boxes = results.boxes

    person_count = motorcycle_count = helmet_count = 0
    annotated = frame_bgr.copy()

    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        cls_ids = boxes.cls.cpu().numpy()
        confs = boxes.conf.cpu().numpy()

        for box, cls_id, c in zip(xyxy, cls_ids, confs):
            if c < conf_threshold:
                continue
            class_name = names[int(cls_id)]
            x1, y1, x2, y2 = map(int, box)

            if class_name == person_label:
                color = (0, 255, 0)
                person_count += 1
            elif class_name == motorcycle_label:
                color = (255, 0, 0)
                motorcycle_count += 1
            elif class_name == helmet_label:
                color = (0, 255, 255)
                helmet_count += 1
            else:
                color = (255, 255, 255)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(annotated, f"{class_name} {c:.2f}", (x1, max(0, y1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    violations = []
    if motorcycle_count > 0 and person_count > 2:
        violations.append("Triple Riding")
    if person_count > 0 and helmet_count == 0:
        violations.append("No Helmet")

    cv2.putText(annotated, f"P:{person_count} M:{motorcycle_count} H:{helmet_count}",
                (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    if violations:
        cv2.putText(annotated, f"Violations: {' | '.join(violations)}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)

    return annotated, violations


# ---------- Paths & constants ----------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
EVIDENCE_DIR = os.path.join(BASE_DIR, "evidence")
CSV_PATH = os.path.join(BASE_DIR, "violations.csv")
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "yolov8n.pt")  # YOLOv8n weights in project root


# ---------- Helpers ----------
def ensure_directories_and_files():
    """Create evidence folder and CSV file (with header) if they don't exist."""
    os.makedirs(EVIDENCE_DIR, exist_ok=True)

    if not os.path.exists(CSV_PATH):
        with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["timestamp", "violation_type", "image_filename"])


def save_violation(frame_bgr, violation_type):
    """
    Save violation frame as image in evidence folder and log record to CSV.
    Returns (timestamp_str, image_filename).
    """
    timestamp = datetime.now().isoformat(timespec="seconds")
    safe_timestamp = timestamp.replace(":", "-")
    image_filename = f"{violation_type.lower().replace(' ', '_')}_{safe_timestamp}.jpg"
    image_path = os.path.join(EVIDENCE_DIR, image_filename)

    # Save frame as image
    cv2.imwrite(image_path, frame_bgr)

    # Log to CSV
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([timestamp, violation_type, image_filename])

    return timestamp, image_filename, image_path


@st.cache_resource
def load_model(model_path: str):
    """
    Load YOLO model once and cache it across reruns.
    """
    model = YOLO(model_path)
    return model


def get_email_config_from_sidebar():
    """Read email configuration from sidebar controls."""
    st.sidebar.subheader("Email alert settings")

    enable_email = st.sidebar.checkbox("Enable email alerts", value=False)

    smtp_server = st.sidebar.text_input("SMTP server", value="smtp.gmail.com")
    smtp_port = st.sidebar.number_input("SMTP port", min_value=1, max_value=65535, value=465)

    sender_email = st.sidebar.text_input("Sender email address")
    sender_password = st.sidebar.text_input("Sender email password / app password", type="password")
    receiver_email = st.sidebar.text_input("Receiver email address")

    return {
        "enabled": enable_email,
        "smtp_server": smtp_server,
        "smtp_port": int(smtp_port),
        "sender_email": sender_email,
        "sender_password": sender_password,
        "receiver_email": receiver_email,
    }


def email_config_is_complete(cfg) -> bool:
    """Check if all necessary email config fields are filled in."""
    required_keys = ["smtp_server", "smtp_port", "sender_email", "sender_password", "receiver_email"]
    return all(cfg.get(k) for k in required_keys)


# ---------- Streamlit app ----------
def main():
    # Must be first Streamlit command
    st.set_page_config(
        page_title="Helmet & Triple Riding Detection",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.title("Real-Time Helmet & Triple Riding Detection")
    st.caption("Simplified demo using YOLOv8n, Streamlit, and email alerts.")

    ensure_directories_and_files()

    st.sidebar.title("Configuration")

    # Model path config (optionally override if you have a custom helmet model)
    st.sidebar.subheader("Model settings")
    model_path = st.sidebar.text_input(
        "YOLOv8 model path",
        value=DEFAULT_MODEL_PATH,
        help=(
            "Path to your YOLOv8 weights file. "
            "Defaults to 'yolov8n.pt' in this folder. "
            "For accurate helmet detection, use a custom model "
            "trained with a 'helmet' class."
        ),
    )

    # Validate model path before loading
    if not os.path.exists(model_path):
        st.error(f"Model file not found at: {model_path}")
        st.info("Ensure yolov8n.pt exists in the project folder. It will download on first YOLO run.")
        st.stop()

    email_cfg = get_email_config_from_sidebar()

    st.subheader("Input source")
    source_type = st.radio("Choose input source:", ["Video file", "Webcam"], horizontal=True)

    frame_display = st.empty()
    info_placeholder = st.empty()

    # Show initial instruction so the main area isn't blank
    with frame_display.container():
        st.info("👆 Select **Video file** or **Webcam** above, then upload a video or click **Start webcam** to begin detection.")

    def handle_violations(frame_bgr, violations, _email_cfg):
        """Save evidence, log CSV, and send optional email for each violation."""
        for violation_type in violations:
            timestamp, image_filename, image_path = save_violation(frame_bgr, violation_type)

            info_placeholder.warning(
                f"Violation detected: {violation_type} at {timestamp} "
                f"(saved as {image_filename})"
            )

            # Optional email alert
            if _email_cfg["enabled"]:
                if not email_config_is_complete(_email_cfg):
                    st.sidebar.error("Email alerts enabled, but configuration is incomplete.")
                    continue

                subject = f"Traffic Violation Detected: {violation_type}"
                body = (
                    f"A traffic violation has been detected.\n\n"
                    f"Type: {violation_type}\n"
                    f"Timestamp: {timestamp}\n"
                    f"Evidence file: {image_filename}\n"
                )

                try:
                    send_email_alert(
                        smtp_server=_email_cfg["smtp_server"],
                        smtp_port=_email_cfg["smtp_port"],
                        sender_email=_email_cfg["sender_email"],
                        sender_password=_email_cfg["sender_password"],
                        receiver_email=_email_cfg["receiver_email"],
                        subject=subject,
                        body=body,
                        image_path=image_path,
                    )
                except Exception as e:
                    st.sidebar.error(f"Failed to send email: {e}")

    if source_type == "Video file":
        uploaded_video = st.file_uploader(
            "Upload a video file",
            type=["mp4", "avi", "mov", "mkv"],
        )

        if uploaded_video is not None:
            st.success("Video file uploaded. Click 'Start analysis' to begin.")

        if st.button("Start analysis", type="primary"):
            if uploaded_video is None:
                st.error("Please upload a video file first.")
                st.stop()

            # Load model on first use (with spinner so UI doesn't appear frozen)
            with st.spinner("Loading YOLO model (first time may take 10–30 seconds)..."):
                model = load_model(model_path)

            # Save uploaded file to a temporary file for OpenCV
            temp_video = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
            temp_video.write(uploaded_video.read())
            temp_video.close()

            cap = cv2.VideoCapture(temp_video.name)

            frame_count = 0

            while True:
                ret, frame_bgr = cap.read()
                if not ret:
                    break

                frame_count += 1

                # Optionally skip some frames to speed up processing
                if frame_count % 2 != 0:
                    continue

                annotated_frame, violations = detect_violations(frame_bgr, model)

                # Convert BGR to RGB for display in Streamlit
                frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                frame_display.image(frame_rgb, channels="RGB", caption=f"Frame {frame_count}")

                if violations:
                    handle_violations(frame_bgr, violations, email_cfg)

            cap.release()
            os.unlink(temp_video.name)
            st.success("Video analysis completed.")

    else:  # Webcam
        st.info("Webcam mode: click 'Start webcam' to begin. Processing will stop after you click 'Stop webcam' or close the app.")

        start_webcam = st.button("Start webcam", type="primary")

        if start_webcam:
            # Load model on first use
            with st.spinner("Loading YOLO model (first time may take 10–30 seconds)..."):
                model = load_model(model_path)

            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                st.error("Unable to access webcam.")
            else:
                # Process up to 300 frames (~10 sec at 30fps); Streamlit blocks during loop
                max_frames = 300
                for _ in range(max_frames):
                    ret, frame_bgr = cap.read()
                    if not ret:
                        break

                    annotated_frame, violations = detect_violations(frame_bgr, model)

                    frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
                    frame_display.image(frame_rgb, channels="RGB")

                    if violations:
                        handle_violations(frame_bgr, violations, email_cfg)

            cap.release()
            st.success("Webcam session ended. Click 'Start webcam' to run again.")


if __name__ == "__main__":
    main()