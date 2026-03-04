"""
Detection logic for:
- Person
- Motorcycle
- Helmet (if the model has a 'helmet' class)

And higher-level violation rules:
- Triple riding: > 2 persons and at least 1 motorcycle
- Helmet violation: >= 1 person and 0 helmets
"""

from typing import List, Tuple

import cv2
import numpy as np
from ultralytics import YOLO


def detect_violations(
    frame_bgr: np.ndarray,
    model: YOLO,
    person_label: str = "person",
    motorcycle_label: str = "motorcycle",
    helmet_label: str = "helmet",
    conf_threshold: float = 0.4,
) -> Tuple[np.ndarray, List[str]]:
    """
    Run YOLO detection on the frame and apply simple violation logic.

    Returns:
        annotated_frame: frame with bounding boxes and labels
        violations: list of violation strings, e.g. ["Triple Riding", "No Helmet"]
    """
    # Run inference (model chooses CPU or GPU automatically)
    results = model(frame_bgr, verbose=False)[0]

    names = results.names  # mapping from class index to class name
    boxes = results.boxes

    person_count = 0
    motorcycle_count = 0
    helmet_count = 0

    annotated = frame_bgr.copy()

    if boxes is not None and len(boxes) > 0:
        xyxy = boxes.xyxy.cpu().numpy()
        cls = boxes.cls.cpu().numpy()
        conf = boxes.conf.cpu().numpy()

        for box, cls_id, c in zip(xyxy, cls, conf):
            if c < conf_threshold:
                continue

            class_name = names[int(cls_id)]

            x1, y1, x2, y2 = map(int, box)

            # Choose a color based on class
            if class_name == person_label:
                color = (0, 255, 0)  # green
                person_count += 1
            elif class_name == motorcycle_label:
                color = (255, 0, 0)  # blue
                motorcycle_count += 1
            elif class_name == helmet_label:
                color = (0, 255, 255)  # yellow
                helmet_count += 1
            else:
                color = (255, 255, 255)  # white for other classes

            label = f"{class_name} {c:.2f}"
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(0, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

    # Simple violation rules
    violations: List[str] = []

    # Triple riding: more than 2 persons and at least one motorcycle
    if motorcycle_count > 0 and person_count > 2:
        violations.append("Triple Riding")

    # Helmet violation: at least one person but zero helmets
    # (Requires a model that actually has a 'helmet' class)
    if person_count > 0 and helmet_count == 0:
        violations.append("No Helmet")

    # Overlay counters for debugging/visualization
    info_text = f"Persons: {person_count} | Motorcycles: {motorcycle_count} | Helmets: {helmet_count}"
    cv2.putText(
        annotated,
        info_text,
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )

    if violations:
        violation_text = " | ".join(violations)
        cv2.putText(
            annotated,
            f"Violations: {violation_text}",
            (10, 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

    return annotated, violations