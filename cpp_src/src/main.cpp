#include <iostream>
#include <opencv2/opencv.hpp>
#include "Camera.hpp"
#include "YoloSeg.hpp"
#include <chrono>

using namespace cv;
using namespace std;

// Colors for segmentation
static std::vector<Scalar> colors;

void generateColors() {
    RNG rng(12345);
    for (int i = 0; i < 100; ++i) {
        colors.push_back(Scalar(rng.uniform(0, 255), rng.uniform(0, 255), rng.uniform(0, 255)));
    }
}

int main(int argc, char** argv) {
    generateColors();
    
    // 1. Setup Camera
    Camera cam(0); 
    
    // 2. Setup Model
    // Ensure you have run python export first!
    std::string modelPath = "../yolo11n-seg.onnx"; 
    // Check if simple CPU or CUDA
    YoloSeg yolo(modelPath, true); 
    
    Mat frame;
    std::cout << "Starting Loop..." << std::endl;
    
    while (true) {
        auto start = std::chrono::high_resolution_clock::now();
        
        frame = cam.getLatestFrame();
        if (frame.empty()) {
            continue;
        }
        
        // 3. Inference
        std::vector<Detection> results = yolo.detect(frame);
        
        // 4. Visualization
        Mat overlay = frame.clone();
        
        for (auto& det : results) {
            // Heuristic Check
            if (YoloSeg::isLikelyFan(det, frame.rows)) {
                det.className = "ceiling fan";
                det.class_id = 999; // Custom ID
            }
            
            // Draw Mask
            Scalar color = (det.class_id == 999) ? Scalar(255, 255, 0) : colors[det.class_id % colors.size()];
            
            // Apply color to mask region
            // det.mask is CV_8U (0 or 255)
            // We want to blend color
            
            // Create a colored image for the mask
            Mat colorMask(frame.size(), frame.type(), color);
            
            // Blend only where mask is 255
            // frame = frame * alpha + colorMask * (1-alpha)
            // But only inside the mask
            
            // Efficient Mask Overlay
            // ROI where mask is true
            // We can use bitwise operations and addWeighted, but let's iterate or use Mat ops
            
            // 2. Create a colored mask visualization
            // Extract the region of the mask
            // Actually, `addWeighted` is full image, we need masked addWeighted
            
            // Approach: 
            // 1. Get region of interest from mask
            // 2. Blend 'overlay' with 'color' using mask
            
            // Simple approach for visual ease
            // overlay[mask > 0] = overlay[mask > 0] * 0.5 + color * 0.5
            // OpenCV C++ isn't as clean as numpy for this
            
            // We will draw contours of the mask for speed + semi-transparent fill
            // Find contours
            std::vector<std::vector<Point>> contours;
            findContours(det.mask, contours, RETR_EXTERNAL, CHAIN_APPROX_SIMPLE);
            drawContours(overlay, contours, -1, color, -1); // Fill
            drawContours(frame, contours, -1, color, 2); // Border
        }
        
        // Blend overlay
        addWeighted(overlay, 0.4, frame, 0.6, 0, frame);
        
        // Draw Boxes & Labels
        for (const auto& det : results) {
            Scalar color = (det.class_id == 999) ? Scalar(255, 255, 0) : colors[det.class_id % colors.size()];
            
            rectangle(frame, det.box, color, 2);
            
            string label = det.className + " " + to_string(det.confidence).substr(0, 4);
            int baseLine;
            Size labelSize = getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseLine);
            
            rectangle(frame, Point(det.box.x, det.box.y - labelSize.height),
                      Point(det.box.x + labelSize.width, det.box.y + baseLine), color, FILLED);
            putText(frame, label, Point(det.box.x, det.box.y), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(0,0,0), 1);
        }

        // FPS
        auto end = std::chrono::high_resolution_clock::now();
        double dt = std::chrono::duration<double>(end - start).count();
        double fps = 1.0 / dt;
        
        putText(frame, "FPS: " + to_string(int(fps)), Point(20, 40), FONT_HERSHEY_SIMPLEX, 1, Scalar(0, 255, 0), 2);
        
        imshow("YOLO11 Live Segmentation C++", frame);
        
        if (waitKey(1) == 27) break; // ESC
    }
    
    return 0;
}
