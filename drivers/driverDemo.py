import cv2
import time
import os
import numpy as np
import pygame
import csv
from ultralytics import YOLO
from picamera2 import Picamera2
from datetime import datetime

#Config
YOLOPATH = "models/yolo11n-pose.pt"  
RESOLUTION = (256, 192)
FPS = 24
NOISE = "sounds/alarm.mp3" 
RECPATH = "detections"
LOGPATH = os.path.join(RECPATH, "log.csv")
os.makedirs(RECPATH, exist_ok=True)

drawing = False
zoneCoords = []
done = False

pygame.mixer.init()

cam1 = Picamera2(0)
cam2 = Picamera2(1)
config = {"size": RESOLUTION, "format": "RGB888"}
cam1.configure(cam1.create_preview_configuration(config))
cam2.configure(cam2.create_preview_configuration(config))
cam1.start()
cam2.start()

#Init model + alarm
model = YOLO(YOLOPATH)
pygame.mixer.music.load(NOISE)

#Helper Methods
def play():
    if not pygame.mixer.music.get_busy():
        pygame.mixer.music.play()

def pause():
    pygame.mixer.music.stop()

def drawNoZone(event, x, y, flags, param):
    global drawing, zoneCoords, done
    if done:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        zoneCoords.append((x, y))
    elif event == cv2.EVENT_RBUTTONDOWN:  # right-click to finish polygon
        done = True

def mergeCameras():
    frame1 = cv2.cvtColor(cam1.capture_array(), cv2.COLOR_RGB2BGR)
    frame2 = cv2.cvtColor(cam2.capture_array(), cv2.COLOR_RGB2BGR)
    return frame1, frame2

def detectPerson(results, zone):
    if zone is None or len(zone) < 3:
        return False
    for r in results:
        for box in r.boxes:
            if int(box.cls[0]) == 0:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1 + x2)//2, (y1 + y2)//2
                if cv2.pointPolygonTest(np.array(zone, np.int32), (cx, cy), False) >= 0:
                    return True
    return False

def analysis(vidPath):
    cap = cv2.VideoCapture(vidPath)
    totalFrames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    duration = totalFrames / fps if fps > 0 else 0
    person_frames = 0

    # Reuse the YOLO model for analysis
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model(frame, imgsz=RESOLUTION[0], verbose=False)
        for r in results:
            if len(r.boxes) > 0:
                person_frames += 1
                break
    cap.release()

    # Calculate detection stats
    detection_ratio = person_frames / totalFrames if totalFrames > 0 else 0
    time_detected = detection_ratio * duration

    # Create summary text
    sum1 = (
        f"The recorded video '{os.path.basename(vidPath)}' lasted approximately "
        f"{duration:.1f} seconds. During this time, a person was detected in about "
        f"{detection_ratio*100:.1f}% of the frames, corresponding to roughly {time_detected:.1f} seconds."
    )
    sum2 = (
        "This suggests that one or more individuals were present within the monitored zone "
        "for a portion of the recording. The detections were consistent with movement or "
        "presence in the designated alarm area, potentially indicating a relevant event."
    )
    sumText = sum1 + "\n\n" + sum2

    # Save to CSV
    logIsReal = os.path.isfile(LOGPATH)
    with open(LOGPATH, "a", newline="") as f:
        writer = csv.writer(f)
        if not logIsReal:
            writer.writerow(["Filename", "Video Length (s)", "Frames", "FPS", "Frames with Person", "Person Duration (s)", "Generated At"])
        writer.writerow([
            os.path.basename(vidPath),
            round(duration, 2),
            totalFrames,
            round(fps, 1),
            person_frames,
            round(time_detected, 2),
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ])

    print(f"🧠 Analysis complete for {os.path.basename(vidPath)}")
    print(sumText)
    return sumText


#1) Test Cameras
print("Testing cameras: press 'n' to continue.")
while True:
    frame1, frame2 = mergeCameras()
    combined = cv2.hconcat([frame1, frame2])
    cv2.imshow("Camera Test", combined)
    key = cv2.waitKey(1) & 0xFF
    if key in [ord('n'), ord('N')]:
        cv2.destroyAllWindows()
        break
    elif key == 27:
        exit()

#2) Test Model
print("Testing YOLO (person only): press 'n' to continue.")
while True:
    frame1, frame2 = mergeCameras()
    results_a = model(frame1, imgsz=RESOLUTION[0], verbose=False)
    results_b = model(frame2, imgsz=RESOLUTION[0], verbose=False)
    annotated = cv2.hconcat([results_a[0].plot(), results_b[0].plot()])
    cv2.imshow("YOLO Test (Person Only)", annotated)
    key = cv2.waitKey(1) & 0xFF
    if key in [ord('n'), ord('N')]:
        cv2.destroyAllWindows()
        break
    elif key == 27:
        exit()

#3) Init NoZones
print("Draw ALARM ZONE for Camera A: left-click to place points, right-click to fill zone.")
zoneCoords = []
done = False
cv2.namedWindow("Draw Zone A")
cv2.setMouseCallback("Draw Zone A", drawNoZone)

while True:
    frame1, _ = mergeCameras()
    if len(zoneCoords) > 1:
        pts = np.array(zoneCoords, np.int32)
        cv2.polylines(frame1, [pts], done, (0, 255, 0), 2)
    cv2.imshow("Draw Zone A", frame1)
    key = cv2.waitKey(1) & 0xFF
    if done or key in [ord('n'), ord('N')]:
        zone_a = np.array(zoneCoords, np.int32)
        cv2.destroyAllWindows()
        break
    elif key == 27:
        exit()

print("Draw ALARM ZONE for Camera B: left-click to place points, right-click to fill zone.")
zoneCoords = []
done = False
cv2.namedWindow("Draw Zone B")
cv2.setMouseCallback("Draw Zone B", drawNoZone)

while True:
    _, frame2 = mergeCameras()
    if len(zoneCoords) > 1:
        pts = np.array(zoneCoords, np.int32)
        cv2.polylines(frame2, [pts], done, (0, 255, 0), 2)
    cv2.imshow("Draw Zone B", frame2)
    key = cv2.waitKey(1) & 0xFF
    if done or key in [ord('n'), ord('N')]:
        zone_b = np.array(zoneCoords, np.int32)
        cv2.destroyAllWindows()
        break
    elif key == 27:
        exit()

#4) Run Detection
print("STEP 4: Running detection. Press 'q' to exit.")

recording = False
last_detect_time = 0
vidWriter = None
vidPath = None
fourcc = cv2.VideoWriter_fourcc(*'mp4v')

def start_recording():
    global recording, vidWriter, vidPath
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    vidPath = os.path.join(RECPATH, f"person_{timestamp}.mp4")
    print(f"🎥 Recording started: {vidPath}")
    vidWriter = cv2.VideoWriter(vidPath, fourcc, FPS, (RESOLUTION[0]*2, RESOLUTION[1]))
    recording = True

def stop_recording():
    global recording, vidWriter
    if recording and vidWriter is not None:
        print("💾 Recording stopped.")
        vidWriter.release()
        vidWriter = None
        recording = False
        analysis(vidPath)

while True:
    start_t = time.time()
    f_a, f_b = mergeCameras()
    res_a = model(f_a, imgsz=RESOLUTION[0], verbose=False)
    res_b = model(f_b, imgsz=RESOLUTION[0], verbose=False)

    alarm_a = detectPerson(res_a, zone_a)
    alarm_b = detectPerson(res_b, zone_b)
    person_detected = alarm_a or alarm_b

    # ALARM
    if person_detected:
        play()
        last_detect_time = time.time()
    else:
        # small cooldown to avoid flicker
        if time.time() - last_detect_time > 2:
            pause()

    # RECORDING LOGIC
    combined_raw = cv2.hconcat([f_a, f_b])  # raw video (no annotations)
    if person_detected:
        if not recording:
            start_recording()
        if vidWriter is not None:
            vidWriter.write(combined_raw)
    else:
        if recording and time.time() - last_detect_time > 2:
            stop_recording()

    # Display annotated detection
    annotated_a = res_a[0].plot()
    annotated_b = res_b[0].plot()
    cv2.polylines(annotated_a, [zone_a], True, (0, 255, 0), 2)
    cv2.polylines(annotated_b, [zone_b], True, (0, 255, 0), 2)
    combined_disp = cv2.hconcat([annotated_a, annotated_b])
    inf_time = (time.time() - start_t) * 1000
    cv2.putText(combined_disp, f"Inference: {inf_time:.1f} ms", (20, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    if recording:
        cv2.putText(combined_disp, "REC", (RESOLUTION[0]*2 - 80, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 3)
    cv2.imshow("Dual-Camera Detection", combined_disp)

    key = cv2.waitKey(1) & 0xFF
    if key in [ord('q'), 27]:
        pause()
        stop_recording()
        break

cv2.destroyAllWindows()
cam1.stop()
cam2.stop()
