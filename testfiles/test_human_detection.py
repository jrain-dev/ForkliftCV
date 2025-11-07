from picamera2 import Picamera2
import cv2
import time
import numpy as np
import sys

def run_preview():
    picam2 = Picamera2()

    try_formats = [
        {"format": "RGB888", "size": (640, 480)},   # 3 channels
        {"format": "XRGB8888", "size": (640, 480)}  # 4 channels (drop alpha)
    ]

    config = None
    for fmt in try_formats:
        try:
            config = picam2.create_preview_configuration(fmt)
            print("Using config:", fmt)
            break
        except Exception as e:
            print(f"Config {fmt} failed: {e}")

    if config is None:
        print("No working preview configuration found. Exiting.")
        return 1

    picam2.configure(config)
    picam2.start()
    time.sleep(0.2)
    hog = cv2.HOGDescriptor()
    hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    print("HOG human detection started — press 'q' to quit.")

    try:
        while True:
            frame = picam2.capture_array()
            if frame is None:
                time.sleep(0.05)
                continue

            if frame.ndim == 3 and frame.shape[2] == 4:
                rgb = frame[:, :, :3]
                #bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif frame.ndim == 3 and frame.shape[2] == 3:
                #bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            #else:
                bgr = frame

            resized = cv2.resize(bgr, (320, 240))

            boxes, weights = hog.detectMultiScale(resized, winStride=(8,8))

            scale_x = bgr.shape[1] / 320
            scale_y = bgr.shape[0] / 240

            for (x, y, w, h) in boxes:
                x1, y1 = int(x * scale_x), int(y * scale_y)
                x2, y2 = int((x + w) * scale_x), int((y + h) * scale_y)
                cv2.rectangle(bgr, (x1, y1), (x2, y2), (0,255,0), 2)

            cv2.imshow("HOG Human Detection", bgr)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        print("Stopped camera and exited cleanly.")
        return 0

if __name__ == "__main__":
    sys.exit(run_preview())
