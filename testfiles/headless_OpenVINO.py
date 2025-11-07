import os
import time
import threading
import numpy as np
import cv2
from picamera2 import Picamera2
from ultralytics import YOLO
from openvino.runtime import Core


CAM_RES = (256, 192)          
MODEL_PT = "yolo11n.pt"       
MODEL_DIR = "yolo11n_openvino_model" 
CONF_THRESH = 0.45
IOU_THRESH = 0.4
FRAME_SKIP = 1                


if not (os.path.exists(os.path.join(MODEL_DIR, "yolo11n.xml"))):
    print("🔄 Exporting YOLOv11n to OpenVINO format...")
    model = YOLO(MODEL_PT)
    model.export(format="openvino")
    print("✅ Model exported.")

#init openvino
ie = Core()
model_ov = ie.read_model(os.path.join(MODEL_DIR, "yolo11n.xml"))
compiled_model = ie.compile_model(model=model_ov, device_name="CPU")
input_layer = compiled_model.input(0)
output_layer = compiled_model.output(0)

print("✅ OpenVINO YOLOv11n loaded.")

#init cameras
picam2_a = Picamera2(0)
picam2_b = Picamera2(1)
config = {"size": CAM_RES, "format": "RGB888"}
picam2_a.configure(picam2_a.create_preview_configuration(main=config))
picam2_b.configure(picam2_b.create_preview_configuration(main=config))
picam2_a.start()
picam2_b.start()

def preprocess(img, size=(640, 640)):
    img_resized = cv2.resize(img, size)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_transposed = np.transpose(img_rgb, (2, 0, 1))
    img_batch = img_transposed[np.newaxis, ...].astype(np.float32) / 255.0
    return img_batch

def decode_openvino_yolo(output, orig_shape, conf_thresh=CONF_THRESH, iou_thresh=IOU_THRESH, model_size=(640,640)):
    """Decode YOLOv11n OpenVINO output to pixel coordinates"""
    out = np.squeeze(output[output_layer])
    if out.ndim != 2:
        raise RuntimeError("Unexpected output shape: " + str(out.shape))
    
    # Detect format
    num_cols = out.shape[1]
    has_obj = num_cols - 5 >= 1
    if has_obj:
        class_scores = out[:,5:]
        confs = out[:,4] * np.max(class_scores, axis=1)
    else:
        class_scores = out[:,4:]
        confs = np.max(class_scores, axis=1)
    
    class_ids = np.argmax(class_scores, axis=1)
    mask = confs > conf_thresh
    if not np.any(mask):
        return []

    xs, ys, ws, hs = out[mask,:4].T
    confs = confs[mask]
    class_ids = class_ids[mask]

    mdl_w, mdl_h = model_size
    x1 = (xs - ws/2) * mdl_w
    y1 = (ys - hs/2) * mdl_h
    x2 = (xs + ws/2) * mdl_w
    y2 = (ys + hs/2) * mdl_h

    # scale to original  resolution
    orig_h, orig_w = orig_shape[:2]
    scale_x = orig_w / mdl_w
    scale_y = orig_h / mdl_h
    x1 *= scale_x
    x2 *= scale_x
    y1 *= scale_y
    y2 *= scale_y

    # prepare boxes
    boxes = np.stack([x1, y1, x2-x1, y2-y1], axis=1).astype(int).tolist()
    confs_list = confs.tolist()
    class_ids_list = class_ids.tolist()

    indices = cv2.dnn.NMSBoxes(boxes, confs_list, conf_thresh, iou_thresh)
    results = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w_box, h_box = boxes[i]
            results.append((x, y, x + w_box, y + h_box, class_ids_list[i], confs_list[i]))
    return results

fps, last_time = 0, time.time()
frame_count = 0

try:
    while True:
        frame_a = picam2_a.capture_array()
        frame_b = picam2_b.capture_array()

        if frame_count % FRAME_SKIP == 0:
            t0 = time.time()
            input_a = preprocess(frame_a)
            out_a = compiled_model(input_a)
            detections_a = decode_openvino_yolo(out_a, frame_a.shape)
            infer_a = (time.time() - t0) * 1000
            person_a = any([cls==0 for *_, cls, _ in detections_a])

            t0 = time.time()
            input_b = preprocess(frame_b)
            out_b = compiled_model(input_b)
            detections_b = decode_openvino_yolo(out_b, frame_b.shape)
            infer_b = (time.time() - t0) * 1000
            person_b = any([cls==0 for *_, cls, _ in detections_b])

            # Headless output
            os.system("clear")
            print("🚶 YOLOv11n OpenVINO Headless Detection")
            print("---------------------------------------")
            print(f"CamA: {infer_a:.1f}ms | Person Detected: {person_a} | Detections: {len(detections_a)}")
            print(f"CamB: {infer_b:.1f}ms | Person Detected: {person_b} | Detections: {len(detections_b)}")
            print(f"FPS: {fps:.1f}")
            print("---------------------------------------")

        frame_count += 1
        now = time.time()
        fps = 0.9*fps + 0.1*(1/(now-last_time))
        last_time = now

except KeyboardInterrupt:
    print("Stopping headless detection...")

finally:
    picam2_a.stop()
    picam2_b.stop()
    print("Cameras stopped.")
