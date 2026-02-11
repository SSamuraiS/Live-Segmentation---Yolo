#pragma once
#include <opencv2/opencv.hpp>
#include <opencv2/dnn.hpp>
#include <vector>
#include <string>

struct Detection {
    int class_id;
    float confidence;
    cv::Rect box;
    cv::Mat mask;
    std::string className;
};

class YoloSeg {
public:
    YoloSeg(const std::string& modelPath, bool useGpu = true);
    std::vector<Detection> detect(const cv::Mat& image);
    
    // Heuristic public helper
    static bool isLikelyFan(const Detection& det, int frameHeight);

private:
    cv::dnn::Net net;
    std::vector<std::string> classNames;
    
    // Parameters
    float confThreshold = 0.30f;
    float nmsThreshold = 0.50f;
    float maskThreshold = 0.50f;
    
    const int targetSize = 640;
    
    // Internal helpers
    void postProcess(std::vector<Detection>& detections, 
                     const std::vector<cv::Mat>& outs, 
                     const cv::Size& originalSize);
};
