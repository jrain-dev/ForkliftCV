import cv2
import time
import os
import numpy as np
from picamera2 import Picamera2
from yolov8_onnx import DetectEngine

os.system("clear")
print("🚀 Starting dual-camera YOLO ONNX person detection...")

# --- Camera setup ---
picam2_a = Picamera2(0)
picam2_b = Picamera2(1)

config_a = {"size": (256, 192), "format": "RGB888"}
config_b = {"size": (640, 480), "format": "RGB888"}

picam2_a.configure(picam2_a.create_preview_configuration(main=config_a))
picam2_b.configure(picam2_b.create_preview_configuration(main=config_b))

picam2_a.start()
picam2_b.start()

engine = DetectEngine(
    model_path="yolo11n.onnx",
    image_size=640,       # gotta match model input
    conf_thres=0.45,
    iou_thres=0.45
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
    for det in detections:
        if len(det) < 6:
            continue
        x1, y1, x2, y2, conf, cls_id = det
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
