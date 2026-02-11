#include "Camera.hpp"
#include <iostream>

Camera::Camera(int deviceId) : running(true) {
    // Try CAP_DSHOW for Windows speedup
    cap.open(deviceId, cv::CAP_DSHOW);
    if (!cap.isOpened()) {
        std::cerr << "Warning: Camera " << deviceId << " not found, trying index 0..." << std::endl;
        cap.open(0, cv::CAP_DSHOW);
    }
    
    // Set properties
    cap.set(cv::CAP_PROP_BUFFERSIZE, 1);
    
    // Initialize frame
    cap.read(currentFrame);
    
    // Start thread
    captureThread = std::thread(&Camera::updateLoop, this);
}

Camera::~Camera() {
    stop();
}

void Camera::stop() {
    running = false;
    if (captureThread.joinable()) {
        captureThread.join();
    }
    if (cap.isOpened()) {
        cap.release();
    }
}

void Camera::updateLoop() {
    cv::Mat tmp;
    while (running && cap.isOpened()) {
        cap.read(tmp);
        if (!tmp.empty()) {
            std::lock_guard<std::mutex> lock(frameMutex);
            currentFrame = tmp.clone();
        } else {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
}

cv::Mat Camera::getLatestFrame() {
    std::lock_guard<std::mutex> lock(frameMutex);
    return currentFrame.empty() ? cv::Mat() : currentFrame.clone();
}
