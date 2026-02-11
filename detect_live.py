import cv2
import time
import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO

# =============================
# CONFIGURATION
# =============================
MODEL_NAME = "yolo11n-seg.pt"   # Upgraded to YOLO11 Nano (Seg)
CONF_THRESHOLD = 0.30           # Lowered to 0.30 to detect EVERYTHING clearly
IOU_THRESHOLD = 0.5
CAMERA_ID = 1                   # Default Camera Index

# =============================
# HARDWARE SELECTION
# =============================
def get_device():
    if torch.cuda.is_available():
        print(f"🚀 GPU Detected: {torch.cuda.get_device_name(0)}")
        return "cuda"
    else:
        print("⚠️ GPU Not Available. Falling back to CPU.")
        return "cpu"

DEVICE = get_device()

# =============================
# LOAD MODEL
# =============================
print(f"⏳ Loading {MODEL_NAME} on {DEVICE}...")
try:
    model = YOLO(MODEL_NAME)
    model.to(DEVICE)
    print("✅ Model loaded successfully!")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    # Fallback to YOLOv8 if 11 fails (just in case of old lib)
    print("⚠️ Attempting fallback to yolov8n-seg.pt...")
    model = YOLO("yolov8n-seg.pt")
    model.to(DEVICE)

# =============================
# CAMERA & THREADING
# =============================
class CameraHandler:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            print(f"⚠️ Camera {src} failed, trying index 0...")
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1) # minimize buffer delay
        self.frame = None
        self.running = True
        self.executor = ThreadPoolExecutor(max_workers=1)
        
        # Start the grab loop
        self.executor.submit(self._update_loop)

        # Wait for camera to warm up
        print("📷 Warming up camera...")
        time.sleep(1.5)

    def _update_loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame
            else:
                pass # Drop frame or handle disconnect

    def get_latest_frame(self):
        if self.frame is not None:
            return self.frame.copy()
        return None

    def release(self):
        self.running = False
        self.executor.shutdown(wait=True)
        self.cap.release()

# =============================
# FAN FILTER (Heuristic)
# =============================
def is_likely_fan(box, cls_id, conf, frame_height):
    # Only check class 4 (Airplane)
    if int(cls_id) != 4:
        return False
    
    # Exception: Very high confidence real planes -> Not a fan
    if conf > 0.75:
        return False
        
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    
    # Heuristic 1: Location (Top 60% of screen)
    center_y = (y1 + y2) / 2
    if center_y > (frame_height * 0.65):
        return False 
        
    # Heuristic 2: Aspect Ratio (Square-ish)
    w = x2 - x1
    h = y2 - y1
    ratio = w / h
    
    # Fans are spinning squares (0.7 to 1.4)
    if 0.7 < ratio < 1.4:
        return True 
        
    return False

# =============================
# MAIN EXECUTION
# =============================
def main():
    cam = CameraHandler(CAMERA_ID)
    
    if cam.get_latest_frame() is None:
        print("❌ Failed to get video feed. internal/external camera not found.")
        cam.release()
        return

    print("🟢 Live View Started. Press 'ESC' to exit.")
    
    prev_time = time.time()
    
    while True:
        # 1. Capture Latest
        raw_frame = cam.get_latest_frame()
        if raw_frame is None:
            continue
            
        # 2. Preprocess
        frame = cv2.resize(raw_frame, (640, 480))
        h, w = frame.shape[:2]

        # 3. Inference
        results = model.track(
            frame, 
            persist=True, 
            conf=CONF_THRESHOLD, 
            iou=IOU_THRESHOLD,
            verbose=False,
            retina_masks=False, 
            device=DEVICE
        )

        # 4. Filter & Visualize
        result = results[0]
        
        keep_indices = []
        fan_boxes = [] # Store fans to draw manually
        
        if result.boxes:
            for i, box in enumerate(result.boxes):
                cls = box.cls[0].item()
                conf = box.conf[0].item()
                
                # Check for Fan disguised as Airplane
                if is_likely_fan(box, cls, conf, h):
                    fan_boxes.append(box) # Save to draw as "Fan"
                    continue              # Remove from YOLO plot (don't show "Airplane")
                
                # Keep everything else (People, Bottles, etc.)
                keep_indices.append(i)

            # Update result to only show Non-Fans
            if len(keep_indices) != len(result.boxes):
                result = result[keep_indices]

        # Draw YOLO Detections (People, Real Planes, etc.)
        annotated = result.plot()

        # Draw Custom "Ceiling Fan" Detections
        for box in fan_boxes:
            x1, y1, x2, y2 = box.xyxy[0].int().tolist()
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 255, 0), 2) # Cyan Box
            # Draw Label
            label = f"Ceiling Fan {box.conf[0]:.2f}"
            t_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0]
            cv2.rectangle(annotated, (x1, y1 - 20), (x1 + t_size[0], y1), (255, 255, 0), -1)
            cv2.putText(annotated, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        # 5. Stats
        curr_time = time.time()

        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        # Display
        cv2.putText(annotated, f"FPS: {int(fps)} ({DEVICE.upper()})", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, f"Model: {MODEL_NAME}", (20, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("YOLO11 Live Segmentation", annotated)

        if cv2.waitKey(1) == 27: # ESC
            break

    cam.release()
    cv2.destroyAllWindows()
    print("👋 Clean exit.")

if __name__ == "__main__":
    main()
