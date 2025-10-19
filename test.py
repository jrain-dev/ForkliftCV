# test_picamera2.py
from picamera2 import Picamera2
import cv2
import time
import numpy as np
import sys

def run_preview():
    picam2 = Picamera2()

    try_formats = [
        {"format": "RGB888", "size": (640, 480)},   
        {"format": "XRGB8888", "size": (640, 480)}  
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

    try:
        while True:
            frame = picam2.capture_array() 
            if frame is None:
                print("Empty frame, retrying...")
                time.sleep(0.05)
                continue

            if frame.ndim == 3 and frame.shape[2] == 4:
                rgb = frame[:, :, :3]
                #bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            elif frame.ndim == 3 and frame.shape[2] == 3:
                #bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            #else:
                print("Unexpected frame shape:", frame.shape)
                bgr = frame

            cv2.imshow("Picamera2 -> OpenCV", bgr)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        picam2.stop()
        cv2.destroyAllWindows()
        print("Stopped camera and exited cleanly.")
        return 0

if __name__ == "__main__":
    sys.exit(run_preview())
