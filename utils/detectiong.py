import cv2
import numpy as np
import supervision as sv
from ultralytics import YOLO
from datetime import datetime

# -----------------------------
# Load Models Once
# -----------------------------
person_model = YOLO("models/person_detector.pt")
vehicle_model = YOLO("models/vehicle_detector_v3.pt")
brand_model = YOLO("models/car-brand-model.pt")  # Car brand model

# -----------------------------
# Classes
# -----------------------------
PERSON_CLASSES = ["person"]
VEHICLE_CLASSES = ["bus", "car", "motor_bike", "truck"]

# -----------------------------
# HSV Color Ranges for Vehicles
# -----------------------------
HSV_COLORS = {
    "black":  ((0,0,0),        (180,255,50)),
    "white":  ((0,0,200),      (180,30,255)),
    "gray":   ((0,0,50),       (180,30,200)),
    "red":    ((0,50,50),      (10,255,255)),
    "orange": ((11,50,50),     (25,255,255)),
    "yellow": ((26,50,50),     (35,255,255)),
    "green":  ((36,50,50),     (85,255,255)),
    "blue":   ((86,50,50),     (125,255,255)),
    "purple": ((126,50,50),    (160,255,255)),
    "pink":   ((161,50,50),    (170,255,255)),
    "brown":  ((10,50,50),     (20,200,150)),
    "cyan":   ((85,50,50),     (95,255,255)),
}

# -----------------------------
# Vehicle Color Detection
# -----------------------------
def detect_vehicle_color_hsv(bgr_image, bbox):

    x1, y1, x2, y2 = [int(v) for v in bbox]

    # Shrink bounding box (remove background influence)
    dx = int((x2 - x1) * 0.05)
    dy = int((y2 - y1) * 0.05)
    x1, y1, x2, y2 = x1 + dx, y1 + dy, x2 - dx, y2 - dy

    roi = bgr_image[y1:y2, x1:x2]
    if roi.size == 0:
        return "unknown"

    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hsv_pixels = hsv.reshape(-1, 3)
    median_hsv = np.median(hsv_pixels, axis=0)

    # Nearest HSV "center"
    best_color = "unknown"
    best_dist = float("inf")

    for name, (lower, upper) in HSV_COLORS.items():
        center = np.array([(l + u) / 2 for l, u in zip(lower, upper)])
        dist = np.linalg.norm(median_hsv - center)
        if dist < best_dist:
            best_dist = dist
            best_color = name

    return best_color

# -----------------------------
# Vehicle Brand Detection
# -----------------------------
def detect_vehicle_brand(bgr_image, bbox):

    x1, y1, x2, y2 = [int(v) for v in bbox]
    roi = bgr_image[y1:y2, x1:x2]

    if roi.size == 0:
        return "unknown"

    roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
    results = brand_model(roi_rgb)[0]
    detections = sv.Detections.from_ultralytics(results)

    if len(detections) == 0:
        return "unknown"

    idx = np.argmax(detections.confidence)
    return detections.data["class_name"][idx]

# -----------------------------
# Main Image Processing
# -----------------------------
def process_image(image, mode="vehicle", conf_thresh=0.3, save_txt=True):

    # Choose model
    model = person_model if mode == "person" else vehicle_model

    # YOLO inference
    frame_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = model(frame_rgb)[0]
    detections = sv.Detections.from_ultralytics(results)

    # Filter by class & confidence
    if len(detections) > 0:
        if mode == "person":
            mask = np.isin(detections.data["class_name"], PERSON_CLASSES)
        else:
            mask = np.isin(detections.data["class_name"], VEHICLE_CLASSES)

        detections = detections[mask]
        detections = detections[detections.confidence >= conf_thresh]

    # Annotators
    box_annotator = sv.BoxAnnotator(thickness=3)
    label_annotator = sv.LabelAnnotator(text_scale=0.7)

    labels = []
    vehicle_data = []

    for i, cls_name in enumerate(detections.data["class_name"]):
        conf = detections.confidence[i]

        if mode == "vehicle":
            bbox = detections.xyxy[i]

            # Color + Brand
            color = detect_vehicle_color_hsv(image, bbox)
            brand = detect_vehicle_brand(image, bbox)

            labels.append(f"{cls_name} ({brand}, {color}) {conf:.2f}")
            vehicle_data.append(f"{cls_name}, {brand}, {color}, {conf:.2f}")

        else:
            labels.append(f"{cls_name} {conf:.2f}")

    # Save TXT
    txt_file = None
    if save_txt and vehicle_data:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        txt_file = f"vehicle_info_{timestamp}.txt"
        with open(txt_file, "w") as f:
            for line in vehicle_data:
                f.write(line + "\n")

    # Annotate image
    annotated_rgb = box_annotator.annotate(frame_rgb, detections)
    annotated_rgb = label_annotator.annotate(annotated_rgb, detections, labels)
    annotated_bgr = cv2.cvtColor(annotated_rgb, cv2.COLOR_RGB2BGR)

    return annotated_bgr, detections, txt_file
