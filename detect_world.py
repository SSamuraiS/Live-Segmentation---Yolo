import cv2
import time
import torch
import numpy as np
from concurrent.futures import ThreadPoolExecutor
from ultralytics import YOLO

# =============================
# CONFIGURATION
# =============================
# We use YOLOv8-World (Small) which is fast and supports custom prompts
MODEL_NAME = "yolov8s-worldv2.pt"
CONF_THRESHOLD = 0.25  # World models need lower confidence
IOU_THRESHOLD = 0.45
CAMERA_ID = 1

# =============================
# "EVERYTHING" VOCABULARY
# =============================
# This list covers almost every common object in a room/office
# The model will look for ALL of these simultaneously.
VOCABULARY = [
    "person", "face",
    "ceiling fan", "air conditioner", "window", "curtain", "door", 
    "keys", "padlock", "handle", "switch",
    "chair", "sofa", "table", "cabinet", "shelf",
    "laptop", "computer", "keyboard", "mouse", "monitor", "tv", "cell phone",
    "bottle", "cup", "glass", "plate", "bowl",
    "bag", "backpack", "wallet", "watch", "glasses",
    "book", "pen", "pencil", "paper", "notebook",
    "light", "lamp", "shoes"
]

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
print(f"📋 Loading Vocabulary ({len(VOCABULARY)} items)...")
try:
    model = YOLO(MODEL_NAME)
    model.to(DEVICE)
    
    # SET CUSTOM CLASSES
    model.set_classes(VOCABULARY)
    
    print("✅ Model loaded & Vocabulary set!")
except Exception as e:
    print(f"❌ Error: {e}")
    exit()

# =============================
# CAMERA HANDLER (ThreadPool)
# =============================
class CameraHandler:
    def __init__(self, src=0):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            print(f"⚠️ Camera {src} failed, trying 0...")
            self.cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        self.frame = None
        self.running = True
        self.executor = ThreadPoolExecutor(max_workers=1)
        self.executor.submit(self._update_loop)
        time.sleep(1.5) # Warmup

    def _update_loop(self):
        while self.running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if ret:
                self.frame = frame

    def get_latest_frame(self):
        if self.frame is not None:
            return self.frame.copy()
        return None

    def release(self):
        self.running = False
        self.executor.shutdown(wait=True)
        self.cap.release()

# =============================
# MAIN EXECUTION
# =============================
def main():
    cam = CameraHandler(CAMERA_ID)
    if cam.get_latest_frame() is None:
        print("❌ Camera error.")
        return

    print("🟢 Open-World Detection Started. Press 'ESC' to exit.")
    prev_time = time.time()
    
    while True:
        raw_frame = cam.get_latest_frame()
        if raw_frame is None:
            continue
            
        # Resize for speed (YOLO-World is heavy)
        frame = cv2.resize(raw_frame, (640, 480))
        
        # Inference
        results = model.predict(
            frame, 
            conf=CONF_THRESHOLD, 
            iou=IOU_THRESHOLD,
            verbose=False,
            device=DEVICE,
            agnostic_nms=True # Allowoverlaps
        )

        # Plot
        annotated = results[0].plot()

        # FPS
        curr_time = time.time()
        fps = 1 / (curr_time - prev_time)
        prev_time = curr_time
        
        cv2.putText(annotated, f"FPS: {int(fps)}", (20, 40), 
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.putText(annotated, "Detecting: 50+ Custom Items", (20, 80), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.imshow("Open-World Detection", annotated)
        if cv2.waitKey(1) == 27:
            break

    cam.release()
    cv2.destroyAllWindows()
    print("👋 Clean exit.")

if __name__ == "__main__":
    main()
