import cv2
import time
import os
from picamera2 import Picamera2
from ultralytics import YOLO

os.system("clear")
print("Starting dual-camera person detection with performance monitor...")

picam2_a = Picamera2(0)
picam2_b = Picamera2(1)

config = {"size": (256, 192), "format": "RGB888"}  # small for faster inference
picam2_a.configure(picam2_a.create_preview_configuration(main=config))
picam2_b.configure(picam2_b.create_preview_configuration(main=config))
picam2_a.start()
picam2_b.start()

model = YOLO("yolo11n.pt")  
fps, last_time = 0, time.time()
FRAME_SKIP = 1
frame_count = 0
inference_a, inference_b = 0, 0
person_detected_a, person_detected_b = False, False
TARGET_MS = 200  
def draw_perf_bar(frame, x, y, inference_time):
    bar_length = 150
    bar_height = 12
    ratio = min(inference_time / TARGET_MS, 1.0)
    color = (0, 255, 0) if inference_time <= TARGET_MS else (0, 0, 255)
    filled_len = int(bar_length * (1 - ratio))
    cv2.rectangle(frame, (x, y), (x + bar_length, y + bar_height), (50, 50, 50), -1)
    cv2.rectangle(frame, (x, y), (x + filled_len, y + bar_height), color, -1)
    cv2.putText(frame, f"{inference_time:.0f}ms", (x, y - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

while True:
    frame_a = picam2_a.capture_array()
    frame_b = picam2_b.capture_array()

    if frame_count % FRAME_SKIP == 0:
       
        t0 = time.time()
        results_a = model(frame_a, verbose=False, conf=0.45, classes=[0])
        inference_a = (time.time() - t0) * 1000
        person_detected_a = len(results_a[0].boxes) > 0
        annotated_a = results_a[0].plot()

        t0 = time.time()
        results_b = model(frame_b, verbose=False, conf=0.45, classes=[0])
        inference_b = (time.time() - t0) * 1000
        person_detected_b = len(results_b[0].boxes) > 0
        annotated_b = results_b[0].plot()

        os.system("clear")
        print("🚶 YOLOv11 Person Detection (Real-Time)")
        print("---------------------------------------")
        print(f"CamA: {inference_a:.1f} ms | Person Detected: {person_detected_a}")
        print(f"CamB: {inference_b:.1f} ms | Person Detected: {person_detected_b}")
        print("---------------------------------------")

        draw_perf_bar(annotated_a, 10, 10, inference_a)
        draw_perf_bar(annotated_b, 10, 10, inference_b)

    combined = cv2.hconcat([annotated_a, annotated_b])

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (now - last_time))
    last_time = now
    cv2.putText(combined, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Dual Cameras - Person Detection", combined)
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
picam2_a.stop()
picam2_b.stop()
