# Real-Time Live Segmentation & Object Detection System using YOLO11

## 📖 Project Overview
This project is a high-performance, real-time computer vision system designed to detect and segment objects via a live camera feed. It represents the culmination of a journey to build a robust perception pipeline, evolving from basic detection models to state-of-the-art segmentation, with significant optimizations for speed and accuracy.

The current system is powered by **YOLO11-Seg**, capable of running in real-time with multithreaded camera capture, custom heuristic filtering, and automatic hardware acceleration.

---

## 🚀 Project Evolution & Journey

This project didn't start at the finish line. It evolved through several key phases, each solving specific problems encountered along the way:

### Phase 1: The Beginning - MobileNetSSD
*   **Goal:** Basic object detection.
*   **Approach:** Used `MobileNetSSD` with Caffe.
*   **Outcome:** It was fast but limited. It could only detect bounding boxes (no segmentation) and had a limited number of classes. Accuracy was often "hit or miss" in complex environments.

### Phase 2: Adding Segmentation - MobileSAM
*   **Goal:** To not just *see* where objects are, but to understand their shape (Segmentation).
*   **Approach:** Integrated `MobileSAM` (Segment Anything Model).
*   **Outcome:** While it provided excellent segmentation, it was **too heavy for real-time use**. The frame rate dropped significantly, making it unusable for a smooth live feed.

### Phase 3: The Sweet Spot - YOLOv8
*   **Goal:** Distinct balance between Speed and Segmentation.
*   **Approach:** Switched to `YOLOv8-Seg` (Nano model).
*   **Outcome:** This was a breakthrough. It offered both detection and segmentation in a single pass, running much faster than SAM.

### Phase 4: State-of-the-Art - YOLO11
*   **Goal:** Maximum possible performance and accuracy.
*   **Approach:** Upgraded to **YOLO11-Seg**.
*   **Outcome:** The system now runs with improved accuracy and efficiency. We also added an **Open World** detection mode using `YOLO-World` to detect arbitrary objects via text prompts.

### Phase 5: Extreme Optimization - ONNX & C++ (Current)
*   **Goal:** Native performance and zero Python overhead.
*   **Approach:**
    1.  **ONNX Runtime:** Converted YOLO11 models to `.onnx` format and wrote a pure ONNX inference engine in Python (`detect_live_onnx.py`). This removes the heavy PyTorch dependency for inference.
    2.  **C++ Migration:** Currently rewriting the entire pipeline in **C++** (`cpp_src/`) using OpenCV DNN and ONNX Runtime C++ API.
*   **Outcome:**
    *   **Python ONNX:** Significant speedup over standard PyTorch inference.
    *   **C++:** The ultimate goal for deployment on edge devices with lower resource usage.

---

## 🛠️ Technical Pipeline & Optimizations

The logic isn't just "run model on image". We built a pipeline to ensure it runs smooth and error-free.

### 1. Multithreaded Camera Capture (`ThreadPoolExecutor`)
*   **Problem:** OpenCV's default `cap.read()` is blocking. If the model takes 30ms to process, the camera buffer fills up with old frames, causing "lag" (what you see happens 1 second later).
*   **Solution:** We implemented a **CameraHandler** class using a `ThreadPoolExecutor`.
    *   A separate thread effectively "greedily" grabs frames as fast as the camera allows.
    *   The main thread always gets the *freshest* frame available, instantly eliminating input lag.

### 2. Intelligent Inference & Fallback
*   **Model:** We use `yolo11n-seg.onnx` (or `.pt`) for the best trade-off between speed and accuracy.
*   **Hardware Agnostic:** The code automatically detects if an **NVIDIA GPU (CUDA)** is available.
    *   If Yes -> Runs on GPU (Lightning fast) 🚀
    *   If No -> Falls back to CPU safely ⚠️
*   **Model Fallback:** If `YOLO11` fails to load (e.g., missing file), the system automatically attempts to load `YOLOv8` so the program doesn't crash.

### 3. Heuristic Logic: "The Ceiling Fan Problem"
*   **Problem:** AI models often confuse ceiling fans with "Airplanes" because of their shape and position.
*   **Solution:** We implemented a custom logic filter `is_likely_fan()`:
    *   **Position Check:** If the "Airplane" is effectively attached to the top of the screeen, it's a fan.
    *   **Shape Check:** If the aspect ratio is square-ish (spinning fan) rather than wide (plane wings), it's a fan.
    *   **Confidence:** Real planes usually have 90%+ confidence; fans usually hover around 40-60%.
*   **Result:** The system now correctly labels them as **"Ceiling Fan"** in a custom color, instead of misclassifying them.

---

## 📂 Project Structure

```
├── main.py               # 🎛️ CENTRAL HUB: Main menu to launch all modes
├── detect_live.py        # ⚡ CORE: YOLO11 Live Segmentation (PyTorch)
├── detect_live_onnx.py   # 🚀 FAST CORE: YOLO11 Live Segmentation (ONNX Runtime)
├── detect_world.py       # 🌍 OPEN WORLD: Detects 50+ vocab items (YOLO-World)
├── cpp_src/              # ⚙️ C++: Native C++ implementation (Work in Progress)
├── camera_test.py        # 📷 UTILITY: Simple script to debug camera feed
├── yolo11n-seg.onnx      # 🧠 MODEL: Optimized ONNX model
├── yolo11n-seg.pt        # 🧠 MODEL: PyTorch weights
├── yolov8n-seg.pt        # 🧠 MODEL: Fallback YOLOv8 weights
└── archive/              # 🧹 HISTORY: Old MobileNet/SAM files are moved here
```

## 💻 How to Run

1.  **Install Requirements** (Ensure you have `ultralytics`, `opencv-python`, `onnxruntime-gpu`, `torch` installed).
2.  **Run the Controller**:
    ```bash
    python main.py
    ```
3.  **Select a Mode**:
    *   `1`: **Live Detection** (Standard YOLO11 Segmentation)
    *   `2`: **Open World** (Detect specific items like bottles, keys, etc.)
    *   `3`: **Test Camera** (Check connection)
    *   `4`: **Archive** (Clean up old files)
    *   *(Note: `detect_live_onnx.py` can be run directly for maximum performance)*

---

## 🏆 Key Achievements
*   **Zero Latency:** Achieved through threaded frame buffering.
*   **False Positive Reduction:** Solved the "Fan = Airplane" issue.
*   **Modular Design:** Easy to switch models or cameras.
*   **Multi-Backend:** Supports both PyTorch and ONNX Runtime.
*   **User-Friendly:** Simple CLI menu to manage the entire system.
