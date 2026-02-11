#pragma once
#include <opencv2/opencv.hpp>
#include <thread>
#include <mutex>
#include <atomic>

class Camera {
public:
    Camera(int deviceId = 0);
    ~Camera();

    cv::Mat getLatestFrame();
    void stop();

private:
    void updateLoop();

    cv::VideoCapture cap;
    std::thread captureThread;
    std::mutex frameMutex;
    cv::Mat currentFrame;
    std::atomic<bool> running;
};
