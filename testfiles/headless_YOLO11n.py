import cv2
import time
import os
from picamera2 import Picamera2
from ultralytics import YOLO

os.system("clear")
print("Starting headless dual-camera person detection with performance monitor...")

CAM_RES = (256, 192)  # small for faster inference

picam2_a = Picamera2(0)
picam2_b = Picamera2(1)

config = {"size": CAM_RES, "format": "RGB888"}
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
TARGET_MS = 200  # target max inference time

try:
    while True:
        frame_a = picam2_a.capture_array()
        frame_b = picam2_b.capture_array()

        if frame_count % FRAME_SKIP == 0:
            t0 = time.time()
            results_a = model(frame_a, verbose=False, conf=0.45, classes=[0])
            inference_a = (time.time() - t0) * 1000
            person_detected_a = len(results_a[0].boxes) > 0

            t0 = time.time()
            results_b = model(frame_b, verbose=False, conf=0.45, classes=[0])
            inference_b = (time.time() - t0) * 1000
            person_detected_b = len(results_b[0].boxes) > 0

            # Print headless log
            os.system("clear")
            print("🚶 YOLOv11 Person Detection (Headless)")
            print("---------------------------------------")
            print(f"CamA: {inference_a:.1f} ms | Person Detected: {person_detected_a}")
            print(f"CamB: {inference_b:.1f} ms | Person Detected: {person_detected_b}")
            print(f"FPS: {fps:.1f}")
            print("---------------------------------------")

        frame_count += 1

        now = time.time()
        fps = 0.9 * fps + 0.1 * (1 / (now - last_time))
        last_time = now

except KeyboardInterrupt:
    print("Stopping headless detection...")

finally:
    picam2_a.stop()
    picam2_b.stop()
    print("Cameras stopped.")
 