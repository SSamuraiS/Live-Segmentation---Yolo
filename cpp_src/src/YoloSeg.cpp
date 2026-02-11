#include "YoloSeg.hpp"
#include <iostream>
#include <fstream>

using namespace cv;
using namespace cv::dnn;
using namespace std;

// COCO Names
static const std::vector<std::string> COCO_CLASSES = {
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
    "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
    "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
    "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
    "hair drier", "toothbrush"
};

YoloSeg::YoloSeg(const std::string& modelPath, bool useGpu) {
    classNames = COCO_CLASSES;
    
    try {
        net = readNetFromONNX(modelPath);
        if (useGpu) {
            std::cout << "Attempting to use CUDA..." << std::endl;
            net.setPreferableBackend(DNN_BACKEND_CUDA);
            net.setPreferableTarget(DNN_TARGET_CUDA);
        } else {
            net.setPreferableBackend(DNN_BACKEND_OPENCV);
            net.setPreferableTarget(DNN_TARGET_CPU);
        }
    } catch (const cv::Exception& e) {
        std::cerr << "Error loading model: " << e.what() << std::endl;
    }
}

std::vector<Detection> YoloSeg::detect(const cv::Mat& image) {
    std::vector<Detection> detections;
    if (image.empty()) return detections;

    // Preprocess
    Mat blob;
    blobFromImage(image, blob, 1.0 / 255.0, Size(targetSize, targetSize), Scalar(), true, false);
    net.setInput(blob);

    // Forward pass
    std::vector<std::string> outNames = net.getUnconnectedOutLayersNames();
    std::vector<Mat> outs;
    net.forward(outs, outNames);

    // outs[0] -> Detection Output (1, 116, 8400) or similar
    // outs[1] -> Proto Masks (1, 32, 160, 160)
    // Note: Export order may vary. Usually output0 is boxes/coeffs, output1 is proto.
    
    // Check shapes to identify which is which
    Mat detOutput, protoOutput;
    
    for (const auto& out : outs) {
        if (out.dims == 3 && out.size[1] > 32) { // The detection tensor (Batch, 4+80+32, 8400)
             detOutput = out;
        } else if (out.dims == 4) { // The proto tensor (Batch, 32, 160, 160)
             protoOutput = out;
        }
    }

    if (detOutput.empty() || protoOutput.empty()) return detections;

    postProcess(detections, {detOutput, protoOutput}, image.size());
    return detections;
}

void YoloSeg::postProcess(std::vector<Detection>& detections, const std::vector<cv::Mat>& outs, const cv::Size& originalSize) {
    // 1. Process Detections
    // Output shape: (Batch, 4 + 80 + 32, 8400)
    // We need to transpose to (8400, 116) for easier row access
    
    Mat det0 = outs[0]; // (1, 116, 8400)
    // Remove batch dim
    Mat preds = det0.reshape(1, det0.size[1]); // (116, 8400)
    preds = preds.t(); // (8400, 116)
    
    float* data = (float*)preds.data;
    
    std::vector<int> classIds;
    std::vector<float> confidences;
    std::vector<Rect> boxes;
    std::vector<std::vector<float>> maskCoeffs;
    
    int rows = preds.rows; // 8400
    int dimensions = preds.cols; // 116 (4 box + 80 class + 32 mask)
    
    // Scaling factors
    float x_factor = (float)originalSize.width / targetSize;
    float y_factor = (float)originalSize.height / targetSize;

    for (int i = 0; i < rows; ++i) {
        float* row = preds.ptr<float>(i);
        
        // Classes are from index 4 to 84 (80 classes)
        float maxProb = 0.0;
        int classId = -1;
        
        // Find Loop max class score
        // We can optimize this but for loop is fine for now
        // A simple max_element
        for (int c = 0; c < 80; ++c) {
            float score = row[4 + c];
            if (score > maxProb) {
                maxProb = score;
                classId = c;
            }
        }
        
        if (maxProb >= confThreshold) {
            // Box
            float cx = row[0];
            float cy = row[1];
            float w = row[2];
            float h = row[3];
            
            int left = int((cx - 0.5 * w) * x_factor);
            int top = int((cy - 0.5 * h) * y_factor);
            int width = int(w * x_factor);
            int height = int(h * y_factor);
            
            boxes.push_back(Rect(left, top, width, height));
            confidences.push_back(maxProb);
            classIds.push_back(classId);
            
            // Mask Coeffs (last 32)
            std::vector<float> coeffs;
            for (int k = 0; k < 32; ++k) {
                coeffs.push_back(row[4 + 80 + k]);
            }
            maskCoeffs.push_back(coeffs);
        }
    }
    
    // NMS
    std::vector<int> indices;
    NMSBoxes(boxes, confidences, confThreshold, nmsThreshold, indices);
    
    // Process Prototypes
    // outs[1] is (1, 32, 160, 160)
    Mat proto = outs[1].reshape(1, {32, 160 * 160}); // (32, 25600)
    
    for (int idx : indices) {
        Detection det;
        det.class_id = classIds[idx];
        det.confidence = confidences[idx];
        det.box = boxes[idx];
        det.className = classNames[det.class_id];
        
        // Generate Mask
        // 1. Multiply Coeffs (1, 32) * Proto (32, 25600) -> (1, 25600)
        Mat mCoeffs = Mat(maskCoeffs[idx]).t(); // (1, 32)
        Mat m = mCoeffs * proto; // (1, 25600)
        m = m.reshape(1, {160, 160}); // (160, 160)
        
        // 2. Sigmoid
        exp(-m, m);
        m = 1.0 / (1.0 + m);
        
        // 3. Resize to Image Size
        Mat resizedMask;
        resize(m, resizedMask, originalSize); 
        
        // 4. Crop to Box (Optimization: Only process within box?)
        // For full frame mask, we just need to threshold it, but we should clear outside the box
        // to avoid "leakage"
        
        // Create full size boolean mask
        det.mask = (resizedMask > maskThreshold);
        
        // Clip to box
        Rect roi(0, 0, originalSize.width, originalSize.height);
        Rect box = det.box & roi;
        if (box.area() > 0) {
            // Keep mask only inside box
            Mat boxMask = det.mask(box).clone();
            det.mask = Mat::zeros(originalSize, CV_8U);
            boxMask.copyTo(det.mask(box));
        }

        detections.push_back(det);
    }
}

bool YoloSeg::isLikelyFan(const Detection& det, int frameHeight) {
    if (det.className == "airplane") {
        if (det.confidence > 0.75) return false; // Real highly confident plane
        
        float cy = det.box.y + det.box.height / 2.0f;
        if (cy > frameHeight * 0.65) return false; // Too low
        
        float w = (float)det.box.width;
        float h = (float)det.box.height;
        float ratio = w / h;
        
        if (ratio > 0.7 && ratio < 1.4) return true; // Square-ish
    }
    return false;
}
