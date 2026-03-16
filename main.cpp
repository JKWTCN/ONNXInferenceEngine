#include <opencv2/opencv.hpp>
#include "ONNXInferenceEngine.h"
int main()
{
    auto engine = std::make_unique<ONNXInferenceEngine>("best.onnx");
    cv::Mat image = cv::imread("test.png");
    if (image.empty())
    {
        std::cerr << "Failed to read image." << std::endl;
        return -1;
    }
    std::vector<MatchResult> results = engine->inference(image);
    for (const auto &result : results)
    {
        std::cout << "Detected object: Class ID = " << result.classId
                  << ", Confidence = " << result.confidence
                  << ", Bounding Box = (" << result.x1 << ", " << result.y1
                  << ", " << result.x2 << ", " << result.y2 << ")" << std::endl;
    }
    return 0;
}