import cv2
from picamera2 import Picamera2
from ultralytics import YOLO
import time

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (320, 240), "format": "RGB888"}  # smaller frame = less compute
)
picam2.configure(config)
picam2.start()

model = YOLO("yolo11n.pt")  #replace this with lighter model later

FRAME_SKIP = 1  # run YOLO on every 2nd frame to reduce CPU usage
frame_count = 0

last_time = time.time()
fps = 0

while True:
    frame = picam2.capture_array()

    # Skip frames 
    if frame_count % FRAME_SKIP == 0:
        results = model(frame, verbose=False)
        annotated_frame = results[0].plot()
    else:
        annotated_frame = frame

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (now - last_time))
    last_time = now
    cv2.putText(
        annotated_frame,
        f"FPS: {fps:.1f}",
        (10, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
    )

    cv2.imshow("Camera", annotated_frame)
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
