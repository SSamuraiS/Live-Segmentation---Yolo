import cv2
import time
import numpy as np
import threading
import onnxruntime as ort
import argparse

# =============================
# CONFIGURATION
# =============================
MODEL_PATH = "yolo11n-seg.onnx"
CONF_THRESHOLD = 0.25
IOU_THRESHOLD = 0.5
MASK_THRESHOLD = 0.5
CAMERA_ID = 1

# COCO Classes (80)
CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
]

# Random Colors
rng = np.random.default_rng(3)
COLORS = rng.uniform(0, 255, size=(len(CLASSES), 3))

# =============================
# MULTITHREADED CAMERA
# =============================
class CameraHandler:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
             self.cap = cv2.VideoCapture(src) # Fallback
        
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.running = True
        self.lock = threading.Lock()
        
        self.thread = threading.Thread(target=self._update_loop)
        self.thread.daemon = True
        self.thread.start()
        
        # Warmup
        time.sleep(1.0)

    def _update_loop(self):
        while self.running:
            ret, frame = self.cap.read()
            if ret:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.01)

    def get_latest_frame(self):
        with self.lock:
            if self.frame is not None:
                return self.frame.copy()
            return None

    def release(self):
        self.running = False
        self.thread.join()
        self.cap.release()

# =============================
# MATH & HEURISTICS
# =============================
def nms(boxes, scores, iou_threshold):
    # Standard NMS
    if len(boxes) == 0: return []
    indices = cv2.dnn.NMSBoxes(boxes, scores, CONF_THRESHOLD, iou_threshold)
    return indices

def sigmoid(x):
    return 1 / (1 + np.exp(-x))

def process_mask(protos, masks_in, bboxes, shape):
    # protos: (32, 160, 160)
    # masks_in: (n, 32)
    # bboxes: (n, 4)
    # shape: (h, w)
    
    c, mh, mw = protos.shape  # CH, 160, 160
    ih, iw = shape
    
    # 1. Matrix Mul: (n, 32) @ (32, 160*160) -> (n, 25600)
    protos_flat = protos.reshape(c, -1)
    masks = masks_in @ protos_flat
    masks = sigmoid(masks)
    masks = masks.reshape(-1, mh, mw) # (n, 160, 160)

    # 2. Resize and Crop
    # Doing full resize is slow, but easy in python
    # Optimization: Up-sample only ROI? For now, full resize
    
    results = []
    
    for i, mask in enumerate(masks):
        # Resize to image size
        m = cv2.resize(mask, (iw, ih))
        m = m > MASK_THRESHOLD
        
        # Crop to box
        x1, y1, w, h = bboxes[i]
        x2, y2 = x1 + w, y1 + h
        
        # Clip
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(iw, x2), min(ih, y2)
        
        full_mask = np.zeros((ih, iw), dtype=bool)
        if x2 > x1 and y2 > y1:
            full_mask[y1:y2, x1:x2] = m[y1:y2, x1:x2]
            
        results.append(full_mask)
        
    return np.array(results) if results else np.empty((0, ih, iw))

def is_likely_fan(class_id, conf, box, frame_height):
    # Heuristic for Fan
    # class 4 is 'airplane'
    if class_id != 4: return False
    
    if conf > 0.75: return False # Too confident to be a fan
    
    x1, y1, w, h = box
    if (y1 + h/2) > (frame_height * 0.65): return False # Too low
    
    ratio = w / h
    if 0.7 < ratio < 1.4: return True
    return False

# =============================
# MAIN
# =============================
# ... (at top of file)
from ultralytics import YOLO
import os

# ...

def main():
    print("🚀 Starting ONNX Live Segmentation...")
    
    # 0. Check & Export Model if needed
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️ {MODEL_PATH} not found. Exporting from YOLO11n-seg.pt...")
        try:
            model = YOLO("yolo11n-seg.pt")
            model.export(format="onnx", opset=12, simplify=True)
            print("✅ Export complete!")
        except Exception as e:
            print(f"❌ Auto-export failed: {e}")
            print("Please run: yolo export model=yolo11n-seg.pt format=onnx")
            return

    # 1. Load ONNX Session
    try:
        providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']
        sess = ort.InferenceSession(MODEL_PATH, providers=providers)
        print(f"✅ Model Loaded using: {sess.get_providers()[0]}")
    except Exception as e:
        print(f"❌ Failed to load model: {e}")
        return


    input_name = sess.get_inputs()[0].name
    
    # 2. Camera
    cam = CameraHandler(CAMERA_ID)
    if cam.get_latest_frame() is None:
        print(f"⏳ Waiting for camera...")
        time.sleep(2)
    
    print("🟢 Running. Press ESC to exit.")
    
    while True:
        frame = cam.get_latest_frame()
        if frame is None: continue
        
        h_orig, w_orig = frame.shape[:2]
        
        # 3. Preprocess
        # Resize to 640x640, Normalized, BCHW
        img = cv2.resize(frame, (640, 640))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = img.transpose(2, 0, 1) # CHW
        img = np.expand_dims(img, 0) # BCHW
        
        # 4. Inference
        t0 = time.time()
        # Outputs: [0]=boxes+seg_coeffs (1, 116, 8400), [1]=protos (1, 32, 160, 160)
        # Note: Output order might swap in export, checking shapes is safest
        outputs = sess.run(None, {input_name: img})
        
        out0 = outputs[0] 
        out1 = outputs[1]
        
        # Identify which is which
        if out0.ndim == 3 and out0.shape[1] > 32: 
            preds = out0 # (1, 116, 8400)
            protos = out1 # (1, 32, 160, 160)
        else:
            preds = out1
            protos = out0

        # 5. Post Process
        # preds: (1, 116, 8400) -> (8400, 116)
        preds = preds[0].T
        
        # Filter by confidence
        scores_max = np.max(preds[:, 4:84], axis=1)
        mask = scores_max > CONF_THRESHOLD
        detections = preds[mask]
        
        boxes = []
        confidences = []
        class_ids = []
        mask_coeffs = []
        
        # Scaling
        x_factor = w_orig / 640
        y_factor = h_orig / 640
        
        for det in detections:
            # Box [cx, cy, w, h]
            cx, cy, w, h = det[0:4]
            # Class
            scores = det[4:84]
            class_id = np.argmax(scores)
            conf = scores[class_id]
            
            # Coeffs
            coeffs = det[84:]
            
            # Convert to xywh top-left
            l = int((cx - 0.5*w) * x_factor)
            t = int((cy - 0.5*h) * y_factor)
            wd = int(w * x_factor)
            ht = int(h * y_factor)
            
            boxes.append([l, t, wd, ht])
            confidences.append(float(conf))
            class_ids.append(int(class_id))
            mask_coeffs.append(coeffs)
            
        # NMS
        indices = nms(boxes, confidences, IOU_THRESHOLD)
        
        # Draw
        if len(indices) > 0:
            indices = np.array(indices).flatten()
            
            # Process Masks for kept indices
            final_coeffs = np.array([mask_coeffs[i] for i in indices])
            final_boxes = np.array([boxes[i] for i in indices])
            
            # Generate Masks
            seg_masks = process_mask(protos[0], final_coeffs, final_boxes, (h_orig, w_orig))
            
            # Overlay
            overlay = frame.copy()
            
            for i, idx in enumerate(indices):
                box = boxes[idx]
                cls_id = class_ids[idx]
                conf = confidences[idx]
                
                # Check Fan
                label = CLASSES[cls_id]
                if is_likely_fan(cls_id, conf, box, h_orig):
                    label = "Ceiling Fan"
                    color = (255, 255, 0) # Cyan
                else:
                    # Common Object Filtering
                    if conf < 0.70: continue
                    color = COLORS[cls_id % len(COLORS)]
                
                # Draw Mask
                m = seg_masks[i]
                # Apply color where mask is True
                # A bit lighter for mask
                overlay[m] = overlay[m] * 0.5 + np.array(color) * 0.5
                
                # Draw Box
                x, y, w, h = box
                cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
                cv2.putText(frame, f"{label} {conf:.2f}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            
            # Blend
            cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

        fps = 1.0 / (time.time() - t0)
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        
        cv2.imshow("ONNX High Performance", frame)
        if cv2.waitKey(1) == 27: break

    cam.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
