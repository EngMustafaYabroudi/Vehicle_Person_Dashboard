import av
import cv2
from ultralytics import YOLO
from streamlit_webrtc import VideoProcessorBase


person_model = YOLO("models/person_detector_18-11-2025.pt")     # ضع موديل الأشخاص
vehicle_model = YOLO("models/vehicle_detector_stage2.pt")   # ضع موديل المركبات



class LiveCamera(VideoProcessorBase):

    def __init__(self):
        super().__init__()
        self.mode = "person"   # القيمة الافتراضية
        self.model = PERSON_MODEL

    def update_mode(self, new_mode):
        """يتم استدعاؤها من واجهة Streamlit بعد تغيير الاختيار"""
        self.mode = new_mode
        self.model = PERSON_MODEL if new_mode == "person" else VEHICLE_MODEL

    def recv(self, frame):

        img = frame.to_ndarray(format="bgr24")

        # التشغيل عبر المودل المناسب
        results = self.model.predict(img, conf=0.4, verbose=False)

        person_count = len(results[0].boxes)

        annotated = results[0].plot()

        cv2.putText(
            annotated,
            f"{self.mode.capitalize()}s: {person_count}",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0, 255, 0),
            3
        )

        return av.VideoFrame.from_ndarray(annotated, format="bgr24")
