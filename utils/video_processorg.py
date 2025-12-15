import cv2
import tempfile
from utils.detectiong import process_image
import streamlit as st

def process_video(uploaded_file, mode="vehicle", skip=1):
    # Save uploaded video to temp file
    input_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    input_tmp.write(uploaded_file.read())
    input_tmp.close()

    cap = cv2.VideoCapture(input_tmp.name)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
    output_path = output_tmp.name
    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    all_vehicle_data = []

    frame_id = 0
    last_frame = None
    progress_bar = st.progress(0)
    status_text = st.empty()

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_id % skip == 0:
            annotated, detections, txt_file = process_image(frame, mode=mode)
            last_frame = annotated
            # Collect vehicle TXT data
            if txt_file:
                with open(txt_file, "r") as f:
                    all_vehicle_data.extend(f.read().splitlines())
        else:
            annotated = last_frame if last_frame is not None else frame

        out.write(annotated)
        frame_id += 1
        progress = int(frame_id / total_frames * 100)
        progress_bar.progress(progress)
        status_text.write(f"Processing: {progress}% ({frame_id}/{total_frames})")

    cap.release()
    out.release()
    status_text.write("✅ Video processing completed!")

    # Save combined TXT
    if all_vehicle_data:
        txt_combined = f"vehicle_colors_video_{frame_id}.txt"
        with open(txt_combined, "w") as f:
            for line in all_vehicle_data:
                f.write(line + "\n")
    else:
        txt_combined = None

    return output_path, txt_combined
