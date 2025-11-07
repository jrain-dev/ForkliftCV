import cv2
import time
import os
import math  
import pygame  
from picamera2 import Picamera2
from ultralytics import YOLO
from pyluna import Luna 

#sensor + alarm config
SENSOR_HEIGHT_M = 0.91  #(3 feet)
FLOOR_DISTANCE_M = 1.22  #(4 feet)
TOLERANCE_M = 0.1  #(10 centimeters)

#tripwire config
Y_TRIPWIRE_A = 150
Y_TRIPWIRE_B = 150

#alarm
ALARM_FILE = "music/alarm.mp3"  # Must be in the same folder

#lidar ports (UART)
LUNA_PORT_A = "/dev/ttyUSB1"
LUNA_PORT_B = "/dev/ttyUSB0"

#lidar distance calc
TARGET_HYPOTENUSE_M = math.sqrt(SENSOR_HEIGHT_M**2 + FLOOR_DISTANCE_M**2)
LIDAR_MIN_DIST_M = TARGET_HYPOTENUSE_M - TOLERANCE_M
LIDAR_MAX_DIST_M = TARGET_HYPOTENUSE_M + TOLERANCE_M

#init alarm
pygame.mixer.init()
try:
    pygame.mixer.music.load(ALARM_FILE)
    print(f"Loaded alarm file: {ALARM_FILE}")
except pygame.error:
    print(f"Error: Could not load {ALARM_FILE}. Alarm will not sound.")
    ALARM_FILE = None

alarm_playing = False

def play_alarm():
    global alarm_playing
    if ALARM_FILE and not alarm_playing:
        print("--- ALARM TRIGGERED ---")
        pygame.mixer.music.play(-1)  # -1 = loop indefinitely
        alarm_playing = True

def stop_alarm():
    global alarm_playing
    if alarm_playing:
        print("--- Alarm Cleared ---")
        pygame.mixer.music.stop()
        alarm_playing = False

#init lidar
try:
    tfluna_a = Luna(LUNA_PORT_A)
    print(f"TF Luna A connected on {LUNA_PORT_A}")
except Exception as e:
    print(f"Error connecting to TF Luna A on {LUNA_PORT_A}: {e}")
    tfluna_a = None

try:
    tfluna_b = Luna(LUNA_PORT_B)
    print(f"TF Luna B connected on {LUNA_PORT_B}")
except Exception as e:
    print(f"Error connecting to TF Luna B on {LUNA_PORT_B}: {e}")
    tfluna_b = None

#init cameras
picam2_a = Picamera2(0)
picam2_b = Picamera2(1)

config = {"size": (256, 192), "format": "RGB888"}
picam2_a.configure(picam2_a.create_preview_configuration(main=config))
picam2_b.configure(picam2_b.create_preview_configuration(main=config))
picam2_a.start()
picam2_b.start()

#init model
model = YOLO("yolov8n-pose.pt") 

#setup
fps, last_time = 0, time.time()
FRAME_SKIP = 1
frame_count = 0
inference_a, inference_b = 0, 0
person_detected_a, person_detected_b = False, False
TARGET_MS = 200

#init performance check 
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

print("Starting sensor fusion person detection...")
print("---------------------------------------")
print(f"Physical Setup: Height={SENSOR_HEIGHT_M}m, Floor Dist={FLOOR_DISTANCE_M}m")
print(f"Target LiDAR Distance: {TARGET_HYPOTENUSE_M:.2f}m")
print(f"LiDAR 'Hot Zone': {LIDAR_MIN_DIST_M:.2f}m to {LIDAR_MAX_DIST_M:.2f}m")
print("---------------------------------------")

while True:
    frame_a = picam2_a.capture_array()
    frame_b = picam2_b.capture_array()
    
    #get lidar
    dist_a_m, dist_b_m = -1, -1
    if tfluna_a:
        dist_a_m = tfluna_a.get_distance(unit='m')
    if tfluna_b:
        dist_b_m = tfluna_b.get_distance(unit='m')

    #check alignment
    zone_a_tripped = (LIDAR_MIN_DIST_M < dist_a_m < LIDAR_MAX_DIST_M)
    zone_b_tripped = (LIDAR_MIN_DIST_M < dist_b_m < LIDAR_MAX_DIST_M)

    if frame_count % FRAME_SKIP == 0:
        #analyze camera a
        t0 = time.time()
        results_a = model(frame_a, verbose=False, conf=0.45, classes=[0])
        inference_a = (time.time() - t0) * 1000
        person_detected_a = len(results_a[0].boxes) > 0
        annotated_a = results_a[0].plot()

        #analyze camera b
        t0 = time.time()
        results_b = model(frame_b, verbose=False, conf=0.45, classes=[0])
        inference_b = (time.time() - t0) * 1000
        person_detected_b = len(results_b[0].boxes) > 0
        annotated_b = results_b[0].plot()

        #alarm booleans
        alarm_A = person_detected_a and zone_a_tripped
        alarm_B = person_detected_b and zone_b_tripped

        if alarm_A or alarm_B:
            play_alarm()
        else:
            stop_alarm()

        #color tripwire
        color_a = (0, 0, 255) if zone_a_tripped else (255, 255, 255)
        color_b = (0, 0, 255) if zone_b_tripped else (255, 255, 255)
        
        cv2.line(annotated_a, (0, Y_TRIPWIRE_A), (config["size"][0], Y_TRIPWIRE_A), color_a, 1)
        cv2.line(annotated_b, (0, Y_TRIPWIRE_B), (config["size"][0], Y_TRIPWIRE_B), color_b, 1)

        #user information
        os.system("clear")
        print("🚶 LiDAR + YOLOv8 Sensor Fusion Tripwire")
        print("-----------------------------------------------------------------")
        print(f"Target Zone: {LIDAR_MIN_DIST_M:.2f}m - {LIDAR_MAX_DIST_M:.2f}m")
        print("-----------------------------------------------------------------")
        print(f"CamA: {inference_a:.1f} ms | Person: {person_detected_a} | LiDAR: {dist_a_m:.2f}m | Zone Tripped: {zone_a_tripped}")
        print(f"CamB: {inference_b:.1f} ms | Person: {person_detected_b} | LiDAR: {dist_b_m:.2f}m | Zone Tripped: {zone_b_tripped}")
        print("-----------------------------------------------------------------")
        print(f"ALARM STATE: {alarm_playing}")

        #draw tripwire
        draw_perf_bar(annotated_a, 10, 10, inference_a)
        draw_perf_bar(annotated_b, 10, 10, inference_b)

    combined = cv2.hconcat([annotated_a, annotated_b])

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (now - last_time))
    last_time = now
    cv2.putText(combined, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow("Dual Cameras - Sensor Fusion", combined)
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

#end everything
stop_alarm()  
if tfluna_a:
    tfluna_a.close_serial()
if tfluna_b:
    tfluna_b.close_serial()
cv2.destroyAllWindows()
picam2_a.stop()
picam2_b.stop()