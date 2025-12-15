import streamlit as st
import numpy as np
import cv2
from streamlit_webrtc import webrtc_streamer
from utils.detectiong import process_image
from utils.video_processorg import process_video

def detection_page(mode="vehicle"):
    st.title("👤 Person Detection" if mode=="person" else "🚗 Vehicle Detection")

    tab1, tab2, tab3 = st.tabs(["🖼️ Image Detection","🎥 Video Detection","📷 Live Camera"])

    with tab1:
        image_file = st.file_uploader("Upload Image", type=["jpg","jpeg","png"])
        if image_file:
            file_bytes = np.frombuffer(image_file.read(), np.uint8)
            img_bgr = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            st.image(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB), caption="Original Image")
            annotated, detections, txt_file = process_image(img_bgr, mode)
            count = len(detections)
            st.image(cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), caption=f"Detected: {count}")
            if txt_file:
                with open(txt_file, "rb") as f:
                    st.download_button("📥 Download Vehicle Colors TXT", f, txt_file, "text/plain")
            _, buffer = cv2.imencode(".png", annotated)
            st.download_button("📥 Download Processed Image", buffer.tobytes(), f"{mode}_processed.png", "image/png")

    with tab2:
        uploaded_video = st.file_uploader("Upload Video", type=["mp4","mov","avi","mkv"])
        if uploaded_video:
            if st.button("▶ Process Video"):
                output_path, txt_file = process_video(uploaded_video, mode)
                with open(output_path, "rb") as f:
                    st.download_button("📥 Download Processed Video", f, f"{mode}_processed.mp4", "video/mp4")
                if txt_file:
                    with open(txt_file, "rb") as f:
                        st.download_button("📥 Download Vehicle Colors TXT", f, txt_file, "text/plain")
