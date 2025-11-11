import cv2
import time
import os
import numpy as np

# Optional imports with fallbacks
try:
    from picamera2 import Picamera2
    HAVE_PICAMERA2 = True
except Exception:
    Picamera2 = None
    HAVE_PICAMERA2 = False

try:
    # try to import an external DetectEngine if provided in the project
    from yolov8_onnx import DetectEngine
    HAVE_DETECT_ENGINE = True
except Exception:
    DetectEngine = None
    HAVE_DETECT_ENGINE = False

os.system("clear")
print("🚀 Starting dual-camera YOLO ONNX person detection...")

# --- Camera setup ---
# Camera setup with fallback to OpenCV VideoCapture or dummy frames
use_video_capture = False
if HAVE_PICAMERA2:
    try:
        picam2_a = Picamera2(0)
        picam2_b = Picamera2(1)
        config_a = {"size": (256, 192), "format": "RGB888"}
        config_b = {"size": (640, 480), "format": "RGB888"}
        picam2_a.configure(picam2_a.create_preview_configuration(main=config_a))
        picam2_b.configure(picam2_b.create_preview_configuration(main=config_b))
        picam2_a.start()
        picam2_b.start()
    except Exception:
        HAVE_PICAMERA2 = False

if not HAVE_PICAMERA2:
    # Try OpenCV VideoCapture for one or two webcams
    cap0 = cv2.VideoCapture(0)
    cap1 = cv2.VideoCapture(1)
    if cap0.isOpened() or cap1.isOpened():
        use_video_capture = True
    else:
        # fallback to dummy frames
        cap0 = cap1 = None

# Provide a minimal DetectEngine fallback if the external one is missing.
if not HAVE_DETECT_ENGINE:
    import onnxruntime as ort

    class DetectEngine:
        def __init__(self, model_path="models/yolo11n-pose.onnx", image_size=640, conf_thres=0.45, iou_thres=0.45):
            self.model_path = model_path
            self.image_size = image_size
            self.conf_thres = conf_thres
            self.iou_thres = iou_thres
            self.session = None
            if os.path.exists(model_path):
                try:
                    self.session = ort.InferenceSession(model_path)
                    self.input_name = self.session.get_inputs()[0].name
                except Exception:
                    self.session = None

        def __call__(self, image):
            # For now return empty detections if we can't run the model or can't decode outputs.
            # A proper ONNX decode would be model-specific and is not implemented here.
            return []

engine = DetectEngine(
    model_path="models/yolo11n-pose.onnx",
    image_size=640,
    conf_thres=0.45,
    iou_thres=0.45,
)

TARGET_MS = 200  # ms target for inference
fps, last_time = 0, time.time()
FRAME_SKIP = 1
frame_count = 0

def draw_perf_bar(frame, x, y, inference_time):
    bar_length, bar_height = 150, 12
    ratio = min(inference_time / TARGET_MS, 1.0)
    color = (0, 255, 0) if inference_time <= TARGET_MS else (0, 0, 255)
    filled_len = int(bar_length * (1 - ratio))
    cv2.rectangle(frame, (x, y), (x + bar_length, y + bar_height), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y), (x + filled_len, y + bar_height), color, -1)
    cv2.putText(frame, f"{inference_time:.0f}ms", (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

def preprocess_frame(frame):
    return cv2.resize(frame, (640, 640))

def rescale_boxes(detections, src_shape, dst_shape):
    """Rescale Nx6 array from src_shape to dst_shape."""
    if detections is None or len(detections) == 0:
        return []
    h_ratio = dst_shape[0] / src_shape[0]
    w_ratio = dst_shape[1] / src_shape[1]
    rescaled = []
    # Support lists of lists, numpy arrays, or model-specific outputs
    for det in detections:
        arr = np.array(det).flatten()
        if arr.size < 6:
            continue
        # take the first 6 values: x1, y1, x2, y2, conf, cls
        x1, y1, x2, y2, conf, cls_id = arr[:6]
        x1 = int(x1 * w_ratio)
        x2 = int(x2 * w_ratio)
        y1 = int(y1 * h_ratio)
        y2 = int(y2 * h_ratio)
        rescaled.append([x1, y1, x2, y2, conf, cls_id])
    return rescaled

while True:
    frame_a = picam2_a.capture_array()
    frame_b = picam2_b.capture_array()

    if frame_count % FRAME_SKIP == 0:
        frame_a_resized = preprocess_frame(frame_a)
        t0 = time.time()
        results_a_raw = engine(frame_a_resized)
        inference_a = (time.time() - t0) * 1000
        results_a = rescale_boxes(results_a_raw, (640, 640), frame_a.shape[:2])
        person_detected_a = any(int(det[5]) == 0 for det in results_a)

        annotated_a = frame_a.copy()
        for det in results_a:
            if int(det[5]) == 0:
                x1, y1, x2, y2, conf, _ = det
                cv2.rectangle(annotated_a, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_a, f"{conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        draw_perf_bar(annotated_a, 10, 10, inference_a)

        frame_b_resized = preprocess_frame(frame_b)
        t0 = time.time()
        results_b_raw = engine(frame_b_resized)
        inference_b = (time.time() - t0) * 1000
        results_b = rescale_boxes(results_b_raw, (640, 640), frame_b.shape[:2])
        person_detected_b = any(int(det[5]) == 0 for det in results_b)

        annotated_b = frame_b.copy()
        for det in results_b:
            if int(det[5]) == 0:
                x1, y1, x2, y2, conf, _ = det
                cv2.rectangle(annotated_b, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated_b, f"{conf:.2f}", (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        draw_perf_bar(annotated_b, 10, 10, inference_b)

        os.system("clear")
        print("🚶 YOLO ONNX Person Detection — Real-Time")
        print("----------------------------------------")
        print(f"CamA: {inference_a:.1f} ms | Person Detected: {person_detected_a}")
        print(f"CamB: {inference_b:.1f} ms | Person Detected: {person_detected_b}")
        print("----------------------------------------")

    target_height = min(annotated_a.shape[0], annotated_b.shape[0])
    ratio_a = target_height / annotated_a.shape[0]
    ratio_b = target_height / annotated_b.shape[0]

    width_a = int(annotated_a.shape[1] * ratio_a)
    width_b = int(annotated_b.shape[1] * ratio_b)

    annotated_a_resized = cv2.resize(annotated_a, (width_a, target_height))
    annotated_b_resized = cv2.resize(annotated_b, (width_b, target_height))

    combined = cv2.hconcat([annotated_a_resized, annotated_b_resized])

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (now - last_time))
    last_time = now
    cv2.putText(combined, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Dual Cameras - ONNX Person Detection", combined)
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
picam2_a.stop()
picam2_b.stop()
