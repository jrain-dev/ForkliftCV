import cv2
import time
import os
import numpy as np

# OpenVINO runtime
try:
    import openvino.runtime as ov
except Exception:
    ov = None

# Camera setup (Picamera2)
from picamera2 import Picamera2

picam2 = Picamera2()
config = picam2.create_preview_configuration(
    main={"size": (320, 240), "format": "RGB888"}
)
picam2.configure(config)
picam2.start()
print(f"Camera configured for: {picam2.camera_config['main']['size']}")
print(f"Camera format: {picam2.camera_config['main']['format']}")

# OpenVINO model path (IR .xml)
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "yolov8n_openvino_model")
MODEL_XML = os.path.normpath(os.path.join(MODEL_DIR, "yolov8n.xml"))

if ov is None:
    raise RuntimeError("openvino.runtime is not available. Please install OpenVINO to run this script.")

core = ov.Core()
model = core.read_model(model=MODEL_XML)
compiled_model = core.compile_model(model, "CPU")

# Get input shape
input_layer = compiled_model.inputs[0]
input_shape = list(input_layer.shape)
if len(input_shape) == 4 and input_shape[1] == 3:
    N, C, H, W = input_shape
    MODEL_FORMAT = "NCHW"
elif len(input_shape) == 4 and input_shape[3] == 3:
    N, H, W, C = input_shape
    MODEL_FORMAT = "NHWC"
else:
    N, C, H, W = input_shape[0], 3, 640, 640
    MODEL_FORMAT = "NCHW"

print(f"Model input shape: {input_shape}, format: {MODEL_FORMAT}, H={H}, W={W}")

# Try load class names from metadata.yaml if present
CLASS_NAMES = {0: "person"}
meta_path = os.path.join(MODEL_DIR, "metadata.yaml")
if os.path.exists(meta_path):
    try:
        import yaml
        with open(meta_path, "r") as f:
            meta = yaml.safe_load(f)
            CLASS_NAMES = {int(k): v for k, v in meta.get("names", {}).items()}
    except Exception:
        pass

CONF_THRES = 0.25
IOU_THRES = 0.45

def preprocess(frame):
    # frame is RGB from Picamera2
    img_resized = cv2.resize(frame, (W, H))
    img_resized = img_resized.astype(np.float32) / 255.0
    if MODEL_FORMAT == "NCHW":
        img_resized = np.transpose(img_resized, (2, 0, 1))
    img_resized = np.expand_dims(img_resized, axis=0)
    return img_resized

def xywh2xyxy(x, y, w, h):
    x1 = x - w / 2
    y1 = y - h / 2
    x2 = x + w / 2
    y2 = y + h / 2
    return x1, y1, x2, y2

def postprocess(outputs, orig_shape):
    # Normalize outputs into a list of numpy arrays
    arrs = []
    if isinstance(outputs, dict):
        arrs = [np.array(v) for v in outputs.values()]
    elif isinstance(outputs, (list, tuple)):
        arrs = [np.array(v) for v in outputs]
    else:
        arrs = [np.array(outputs)]

    # Choose the detection tensor
    out = None
    best_size = 0
    for a in arrs:
        if a is None:
            continue
        if a.size > best_size and a.ndim >= 2:
            out = a
            best_size = a.size

    if out is None:
        for a in arrs:
            if a is not None and a.size > 0:
                out = a
                break

    detections = []
    if out is None or out.size == 0:
        return detections

    # Handle shape variations
    # YOLOv8 typically outputs (1, 84, 8400) or (1, 8400, 84)
    # where 84 = 4 (bbox) + 80 (classes)
    if out.ndim == 3:
        if out.shape[0] == 1:
            out = out[0]  # Remove batch dimension
        
        print(f"After batch removal: shape={out.shape}")
        
        # Check if we need to transpose (channels should be last)
        # If shape is (num_classes+4, num_boxes), transpose to (num_boxes, num_classes+4)
        if out.shape[0] < out.shape[1]:
            print(f"Transposing from {out.shape} to ({out.shape[1]}, {out.shape[0]})")
            out = out.T
        
        print(f"Final shape for processing: {out.shape}")
        print(f"First detection raw: {out[0][:10]}")  # Show first 10 values
    
    if out.ndim < 2:
        return detections

    # Show what we're actually working with AFTER transpose
    print(f"Processing shape: {out.shape}")
    print(f"First row (first detection): {out[0][:10]}")
    print(f"Bbox values: x_c={out[0][0]:.1f}, y_c={out[0][1]:.1f}, w={out[0][2]:.1f}, h={out[0][3]:.1f}")
    print(f"First few class scores: {out[0][4:8]}")

    # Determine number of classes
    if out.shape[1] <= 4:
        return detections
    
    num_classes = out.shape[1] - 4
    
    # Check if values are already activated (sigmoid applied)
    # If max values are > 1, they're likely logits; if all <= 1, already activated
    sample_scores = out[:min(100, len(out)), 4:]
    max_val = np.max(sample_scores)
    needs_sigmoid = max_val > 1.5  # Threshold to detect if sigmoid needed
    
    print(f"Output shape: {out.shape}, num_classes: {num_classes}, max_score_value: {max_val:.3f}, needs_sigmoid: {needs_sigmoid}")
    
    # Debug: print first few detections with high confidence
    debug_count = 0

    for row in out:
        if row.size < 4:
            continue
        
        # YOLOv8 format: [x_center, y_center, width, height, class_scores...]
        x_c, y_c, w_box, h_box = row[:4]
        class_scores_raw = row[4:4 + num_classes]
        
        if class_scores_raw.size == 0:
            continue

        # Apply sigmoid only if needed
        if needs_sigmoid:
            class_scores = 1.0 / (1.0 + np.exp(-class_scores_raw.astype(np.float32)))
        else:
            class_scores = class_scores_raw.astype(np.float32)

        class_id = int(np.argmax(class_scores))
        score = float(class_scores[class_id])
        
        if score < CONF_THRES:
            continue
        
        # Debug first few high-confidence detections
        if debug_count < 3:
            print(f"Detection {debug_count}: x_c={x_c:.1f}, y_c={y_c:.1f}, w={w_box:.1f}, h={h_box:.1f}, score={score:.3f}, class={class_id}")
            debug_count += 1

        # The model outputs coordinates already scaled to the INPUT frame size
        # that was used during export (likely 640x480 or similar)
        # We need to scale from that space to our actual camera frame
        
        # First, let's detect what space the coordinates are in by checking the max values
        # If coordinates are in a reasonable range for our frame, use them directly
        # The debug shows coordinates like [0, 4, 13, 16] which are way too small
        
        # Try scaling assuming model was exported with a specific resolution
        # Check if coords seem to be in model input space (640x640)
        if x_c < W and y_c < H:
            # Coordinates are in model input pixel space (640x640)
            # Scale to camera frame
            x_c_px = x_c * (orig_shape[1] / W)
            y_c_px = y_c * (orig_shape[0] / H)
            w_px = w_box * (orig_shape[1] / W)
            h_px = h_box * (orig_shape[0] / H)
        else:
            # Coordinates might be in a different space - use as-is
            x_c_px = x_c
            y_c_px = y_c
            w_px = w_box
            h_px = h_box
        
        # Convert to corners
        x1, y1, x2, y2 = xywh2xyxy(x_c_px, y_c_px, w_px, h_px)

        # Clamp to frame boundaries
        x1 = max(0, min(orig_shape[1] - 1, x1))
        x2 = max(0, min(orig_shape[1] - 1, x2))
        y1 = max(0, min(orig_shape[0] - 1, y1))
        y2 = max(0, min(orig_shape[0] - 1, y2))

        detections.append([int(x1), int(y1), int(x2), int(y2), score, class_id])

    # Apply NMS
    boxes = []
    scores = []
    for d in detections:
        x1, y1, x2, y2, score, _ = d
        boxes.append([x1, y1, x2 - x1, y2 - y1])
        scores.append(float(score))

    indices = []
    if len(boxes) > 0:
        try:
            idxs = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRES, IOU_THRES)
            if isinstance(idxs, (list, tuple, np.ndarray)):
                indices = [i[0] if isinstance(i, (list, tuple, np.ndarray)) else int(i) for i in idxs]
            else:
                indices = idxs.flatten().tolist()
        except Exception:
            indices = list(range(len(boxes)))

    final = [detections[i] for i in indices]
    return final


FRAME_SKIP = 1
frame_count = 0
last_time = time.time()
fps = 0

window_name = "Camera - OpenVINO YOLOv8n"
cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

DEBUG_PRINT_ONCE = True

def debug_print_outputs(outputs):
    print("\n=== MODEL OUTPUT DEBUG ===")
    if isinstance(outputs, dict):
        for k, v in outputs.items():
            a = np.array(v)
            print(f"Key: {k}")
            print(f"  Shape: {a.shape}, dtype: {a.dtype}")
            print(f"  Min: {a.min():.4f}, Max: {a.max():.4f}, Mean: {a.mean():.4f}")
    elif isinstance(outputs, (list, tuple)):
        for i, v in enumerate(outputs):
            a = np.array(v)
            print(f"Index: {i}")
            print(f"  Shape: {a.shape}, dtype: {a.dtype}")
            print(f"  Min: {a.min():.4f}, Max: {a.max():.4f}, Mean: {a.mean():.4f}")
    else:
        a = np.array(outputs)
        print(f"Single output")
        print(f"  Shape: {a.shape}, dtype: {a.dtype}")
        print(f"  Min: {a.min():.4f}, Max: {a.max():.4f}, Mean: {a.mean():.4f}")
    print("=========================\n")

while True:
    frame = picam2.capture_array()
    # Convert RGB to BGR for OpenCV display
    frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
    annotated_frame = frame_bgr.copy()
    
    if frame_count % FRAME_SKIP == 0:
        inp = preprocess(frame)
        
        input_name = compiled_model.inputs[0].any_name
        try:
            infer_request = compiled_model.create_infer_request()
            raw_outputs = infer_request.infer({input_name: inp})

            def to_numpy(obj, fallback_name=None, idx=None):
                try:
                    if isinstance(obj, np.ndarray):
                        return obj
                    if hasattr(obj, "data"):
                        try:
                            return np.array(obj.data)
                        except Exception:
                            pass
                    if hasattr(obj, "to_numpy"):
                        return obj.to_numpy()
                    if hasattr(obj, "numpy"):
                        return obj.numpy()
                    if fallback_name is not None:
                        try:
                            t = infer_request.get_output_tensor(fallback_name)
                            return np.array(t.data) if hasattr(t, "data") else np.array(t)
                        except Exception:
                            pass
                    if idx is not None:
                        try:
                            t = infer_request.get_output_tensor(idx)
                            return np.array(t.data) if hasattr(t, "data") else np.array(t)
                        except Exception:
                            pass
                except Exception:
                    pass
                return None

            outputs = {}
            if isinstance(raw_outputs, dict):
                for i, (k, v) in enumerate(raw_outputs.items()):
                    arr = to_numpy(v, fallback_name=k, idx=i)
                    outputs[k] = arr if arr is not None else v
            elif isinstance(raw_outputs, (list, tuple)):
                for i, v in enumerate(raw_outputs):
                    arr = to_numpy(v, idx=i)
                    outputs[str(i)] = arr if arr is not None else v
            else:
                arr = to_numpy(raw_outputs, idx=0)
                outputs["0"] = arr if arr is not None else raw_outputs

        except Exception:
            try:
                outputs = compiled_model({input_name: inp})
            except Exception:
                outputs = compiled_model(inp)

        if DEBUG_PRINT_ONCE:
            try:
                debug_print_outputs(outputs)
                DEBUG_PRINT_ONCE = False
            except Exception as e:
                print("Debug print failed:", e)

        dets = postprocess(outputs, frame.shape[:2])
        
        for (x1, y1, x2, y2, score, cls_id) in dets:
            label = CLASS_NAMES.get(cls_id, str(cls_id))
            cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(annotated_frame, f"{label} {score:.2f}", (x1, y1 - 6), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    now = time.time()
    fps = 0.9 * fps + 0.1 * (1 / (now - last_time)) if now != last_time else fps
    last_time = now
    cv2.putText(annotated_frame, f"FPS: {fps:.1f}", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    cv2.imshow(window_name, annotated_frame)
    frame_count += 1

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cv2.destroyAllWindows()
picam2.stop()