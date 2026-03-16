#include <opencv2/opencv.hpp>
#include <onnxruntime_cxx_api.h>
#include <iostream>
#include <vector>
#include <memory>
#include <fstream>
#include <windows.h>
#include <algorithm>
#include <iomanip>
#include <mutex>

struct MatchResult
{
    int x1, y1, x2, y2;    // 长方形四个点坐标
    float confidence;      // 可信度
    int classId;           // 种类 id
};

class ONNXInferenceEngine
{
private:
    Ort::Env env_;
    Ort::SessionOptions session_options_;
    Ort::Session session_;
    Ort::MemoryInfo memory_info_;
    std::vector<const char *> input_names_;
    std::vector<const char *> output_names_;
    std::vector<std::vector<int64_t>> input_shapes_;
    std::vector<std::vector<int64_t>> output_shapes_;
    std::vector<std::string> input_name_strings_;
    std::vector<std::string> output_name_strings_;
    std::vector<std::unique_ptr<char[]>> input_name_chars_;
    std::vector<std::unique_ptr<char[]>> output_name_chars_;

    // 用于记录 Letterbox 参数以还原坐标
    float pad_scale = 1.0f;
    int pad_dw = 0;
    int pad_dh = 0;

    // 线程安全保护
    mutable std::mutex inference_mutex_;

public:
    const std::vector<std::vector<int64_t>> &get_input_shapes() const { return input_shapes_; }
    const std::vector<std::vector<int64_t>> &get_output_shapes() const { return output_shapes_; }

    ONNXInferenceEngine(const std::string &model_path);

    cv::Mat preprocessImage(const cv::Mat &image, const std::vector<int64_t> &input_shape);

    std::vector<float> prepareInputTensor(const cv::Mat &processed_image, const std::vector<int64_t> &input_shape);

    std::vector<float> runInference(const std::vector<float> &input_data);

    std::vector<MatchResult>  visualizeResults(const cv::Mat &original_image, const std::vector<float> &outputs, const std::vector<int64_t> &input_shape);
    std::vector<MatchResult> inference( cv::Mat image);
};