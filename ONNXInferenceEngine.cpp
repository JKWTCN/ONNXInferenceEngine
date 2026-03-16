#include "ONNXInferenceEngine.h"
#include <iostream>
#include <chrono>
#include <iomanip>
#include <sstream>

#ifdef min
#undef min
#endif

#ifdef max
#undef max
#endif

// 简单的日志函数
namespace {
    void LogError(const std::string& message) {
        auto now = std::chrono::system_clock::now();
        auto time = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << "[" << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S") << "] [ERROR] " << message;
        std::cerr << ss.str() << std::endl;
    }

    void LogInfo(const std::string& message) {
        auto now = std::chrono::system_clock::now();
        auto time = std::chrono::system_clock::to_time_t(now);
        std::stringstream ss;
        ss << "[" << std::put_time(std::localtime(&time), "%Y-%m-%d %H:%M:%S") << "] [INFO] " << message;
        std::cout << ss.str() << std::endl;
    }
}

ONNXInferenceEngine::ONNXInferenceEngine(const std::string &model_path)
    : env_(ORT_LOGGING_LEVEL_WARNING, "ONNXInferenceEngine"),
      session_{nullptr},
      memory_info_{nullptr}
{

    memory_info_ = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);

    try
    {
        Ort::AllocatorWithDefaultOptions allocator;

        int size = MultiByteToWideChar(CP_UTF8, 0, model_path.c_str(), -1, nullptr, 0);
        std::wstring wide_model_path(size, 0);
        MultiByteToWideChar(CP_UTF8, 0, model_path.c_str(), -1, &wide_model_path[0], size);
        session_options_.SetIntraOpNumThreads(1);                                           // 设置并行线程数，通常为物理核心数
        session_options_.SetInterOpNumThreads(1);                                          // 设置间操作线程数
        session_options_.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL); // 开启所有图优化
        session_options_.SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL);                   // 使用顺序执行模式，提高线程安全性
        session_ = Ort::Session(env_, wide_model_path.c_str(), session_options_);

        size_t num_input_nodes = session_.GetInputCount();
        size_t num_output_nodes = session_.GetOutputCount();

        for (size_t i = 0; i < num_input_nodes; i++)
        {
            auto input_name_ptr = session_.GetInputNameAllocated(i, allocator);
            std::string input_name(input_name_ptr.get());

            // 分配持久内存并复制字符串
            size_t len = input_name.length() + 1;
            auto char_ptr = std::make_unique<char[]>(len);
            strcpy_s(char_ptr.get(), len, input_name.c_str());
            input_name_chars_.push_back(std::move(char_ptr));
            input_names_.push_back(input_name_chars_.back().get());

            auto input_type_info = session_.GetInputTypeInfo(i);
            auto input_tensor_info = input_type_info.GetTensorTypeAndShapeInfo();

            std::vector<int64_t> input_shape = input_tensor_info.GetShape();
            input_shapes_.push_back(input_shape);

            // std::cout << "输入 " << i << ": " << input_name << " 形状: [";
            // for (size_t j = 0; j < input_shape.size(); j++)
            // {
            //     std::cout << input_shape[j];
            //     if (j < input_shape.size() - 1)
            //         std::cout << ", ";
            // }
            // std::cout << "]" << std::endl;
        }

        for (size_t i = 0; i < num_output_nodes; i++)
        {
            auto output_name_ptr = session_.GetOutputNameAllocated(i, allocator);
            std::string output_name(output_name_ptr.get());

            // 分配持久内存并复制字符串
            size_t len = output_name.length() + 1;
            auto char_ptr = std::make_unique<char[]>(len);
            strcpy_s(char_ptr.get(), len, output_name.c_str());
            output_name_chars_.push_back(std::move(char_ptr));
            output_names_.push_back(output_name_chars_.back().get());

            auto output_type_info = session_.GetOutputTypeInfo(i);
            auto output_tensor_info = output_type_info.GetTensorTypeAndShapeInfo();

            std::vector<int64_t> output_shape = output_tensor_info.GetShape();
            output_shapes_.push_back(output_shape);

            // std::cout << "输出 " << i << ": " << output_name << " 形状: [";
            // for (size_t j = 0; j < output_shape.size(); j++)
            // {
            //     std::cout << output_shape[j];
            //     if (j < output_shape.size() - 1)
            //         std::cout << ", ";
            // }
            // std::cout << "]" << std::endl;
        }
    }
    catch (const Ort::Exception &e)
    {
        std::cerr << "ONNX Runtime 错误: " << e.what() << std::endl;
        throw;
    }
}

cv::Mat ONNXInferenceEngine::preprocessImage(const cv::Mat &image, const std::vector<int64_t> &input_shape)
{
    cv::Mat processed;

    if (image.channels() == 4)
    {
        cv::cvtColor(image, processed, cv::COLOR_BGRA2BGR);
    }
    else if (image.channels() == 1)
    {
        cv::cvtColor(image, processed, cv::COLOR_GRAY2BGR);
    }
    else
    {
        processed = image.clone();
    }

    // Letterbox 预处理：等比缩放并填充黑边
    int target_w = static_cast<int>(input_shape[3]);
    int target_h = static_cast<int>(input_shape[2]);
    int img_w = processed.cols;
    int img_h = processed.rows;

    // 1. 计算缩放比例 (保持比例)
    pad_scale = std::min((float)target_w / img_w, (float)target_h / img_h);
    int new_unpad_w = std::round(img_w * pad_scale);
    int new_unpad_h = std::round(img_h * pad_scale);

    // 2. 计算黑边填充 (Padding)
    pad_dw = (target_w - new_unpad_w) / 2;
    pad_dh = (target_h - new_unpad_h) / 2;

    cv::Mat resized_img;
    cv::resize(processed, resized_img, cv::Size(new_unpad_w, new_unpad_h), 0, 0, cv::INTER_LINEAR);

    // 3. 创建画布并居中放置
    cv::Mat canvas = cv::Mat::zeros(cv::Size(target_w, target_h), CV_8UC3);
    resized_img.copyTo(canvas(cv::Rect(pad_dw, pad_dh, new_unpad_w, new_unpad_h)));

    // 4. 转换为 RGB 并归一化
    cv::cvtColor(canvas, canvas, cv::COLOR_BGR2RGB);
    cv::Mat float_mat;
    canvas.convertTo(float_mat, CV_32FC3, 1.0 / 255.0);

    return float_mat;
}

std::vector<float> ONNXInferenceEngine::prepareInputTensor(const cv::Mat &processed_image, const std::vector<int64_t> &input_shape)
{
    int batch_size = static_cast<int>(input_shape[0]);
    int channels = static_cast<int>(input_shape[1]);
    int height = static_cast<int>(input_shape[2]);
    int width = static_cast<int>(input_shape[3]);

    std::vector<float> input_tensor_values(batch_size * channels * height * width);

    std::vector<cv::Mat> channels_split;
    cv::split(processed_image, channels_split);

    size_t channel_size = height * width;
    for (int i = 0; i < 3; i++)
    {
        // 使用 memcpy 替代逐像素赋值
        std::memcpy(input_tensor_values.data() + i * channel_size,
                    channels_split[i].ptr<float>(),
                    channel_size * sizeof(float));
    }

    return input_tensor_values;
}

std::vector<float> ONNXInferenceEngine::runInference(const std::vector<float> &input_data)
{
    // 线程安全保护
    std::lock_guard<std::mutex> lock(inference_mutex_);

    try {
        // 验证输入数据
        if (input_shapes_.empty() || output_names_.empty())
        {
            LogError("ONNX模型没有输入或输出节点");
            throw std::runtime_error("模型没有输入或输出节点");
        }

        if (input_data.empty())
        {
            LogError("ONNX输入数据为空");
            throw std::runtime_error("输入数据为空");
        }

        const auto &input_shape = input_shapes_[0];

        // 计算并验证输入tensor大小
        size_t input_tensor_size = 1;
        for (auto dim : input_shape)
        {
            input_tensor_size *= dim;
        }

        if (input_data.size() != input_tensor_size)
        {
            std::string error_msg = "输入数据大小(" + std::to_string(input_data.size()) +
                                   ")与期望大小(" + std::to_string(input_tensor_size) + ")不匹配";
            LogError(error_msg);
            throw std::runtime_error(error_msg);
        }

        // 创建输入tensor
        Ort::Value input_tensor = Ort::Value::CreateTensor<float>(
            memory_info_,
            const_cast<float *>(input_data.data()),
            input_tensor_size,
            input_shape.data(),
            input_shape.size());

        std::vector<Ort::Value> input_tensors;
        input_tensors.push_back(std::move(input_tensor));

        // 执行推理
        std::vector<Ort::Value> output_tensors = session_.Run(
            Ort::RunOptions{nullptr},
            input_names_.data(),
            input_tensors.data(),
            input_tensors.size(),
            output_names_.data(),
            output_names_.size());

        if (output_tensors.empty())
        {
            LogError("ONNX推理没有产生任何输出");
            throw std::runtime_error("推理没有产生任何输出");
        }

        // 获取输出数据
        float *output_data = output_tensors[0].GetTensorMutableData<float>();
        if (!output_data)
        {
            LogError("无法获取ONNX输出tensor数据");
            throw std::runtime_error("无法获取输出tensor数据");
        }

        auto output_shape_info = output_tensors[0].GetTensorTypeAndShapeInfo();
        std::vector<int64_t> output_shape = output_shape_info.GetShape();

        size_t output_size = 1;
        for (auto dim : output_shape)
        {
            output_size *= dim;
        }

        if (output_size == 0)
        {
            LogError("ONNX输出tensor大小为0");
            throw std::runtime_error("输出tensor大小为0");
        }

        std::vector<float> results(output_data, output_data + output_size);
        // LogInfo("ONNX推理成功完成");
        return results;

    } catch (const Ort::Exception& e) {
        std::string error_msg = "ONNX Runtime异常: " + std::string(e.what());
        LogError(error_msg);
        throw std::runtime_error(error_msg);
    } catch (const std::exception& e) {
        std::string error_msg = "推理异常: " + std::string(e.what());
        LogError(error_msg);
        throw std::runtime_error(error_msg);
    } catch (...) {
        LogError("ONNX推理发生未知异常");
        throw std::runtime_error("未知的推理异常");
    }
}

std::vector<MatchResult> ONNXInferenceEngine::visualizeResults(const cv::Mat &original_image, const std::vector<float> &outputs, const std::vector<int64_t> &input_shape)
{
    cv::Mat display_image = original_image.clone();

    // std::vector<std::string> class_names = {
    //     "skill_1_1", "skill_0_1", "skill_2_2", "skill_1_2", "skill_0_2",
    //     "skill_3_3", "skill_2_3", "skill_1_3", "skill_0_3"};
    std::vector<MatchResult> matchResults;
    if (outputs.size() >= 6)
    {
        int img_width = original_image.cols;
        int img_height = original_image.rows;

        int model_width = static_cast<int>(input_shape[3]);
        int model_height = static_cast<int>(input_shape[2]);

        float scale_x = static_cast<float>(img_width) / model_width;
        float scale_y = static_cast<float>(img_height) / model_height;

        int detection_count = 0;
        // std::cout << "\n=== 检测结果 ===" << std::endl;
        // std::cout << "原始图像尺寸: " << img_width << "x" << img_height << std::endl;
        // std::cout << "模型输入尺寸: " << model_width << "x" << model_height << std::endl;
        // std::cout << "坐标缩放比例: x=" << scale_x << ", y=" << scale_y << std::endl;

        for (size_t i = 0; i < outputs.size(); i += 6)
        {
            if (i + 5 >= outputs.size())
                break;

            // 参考代码使用的是角点坐标格式，而不是中心点+宽高格式
            float x1 = outputs[i];
            float y1 = outputs[i + 1];
            float x2 = outputs[i + 2];
            float y2 = outputs[i + 3];
            float confidence = outputs[i + 4];
            int class_id = static_cast<int>(outputs[i + 5]);

            if (confidence > 0.3)
            {
                detection_count++;

                // 关键：还原坐标，减去黑边偏移并还原缩放
                float final_x1 = (x1 - pad_dw) / pad_scale;
                float final_y1 = (y1 - pad_dh) / pad_scale;
                float final_x2 = (x2 - pad_dw) / pad_scale;
                float final_y2 = (y2 - pad_dh) / pad_scale;

                // 确保坐标在图像范围内
                final_x1 = std::max(0.0f, final_x1);
                final_y1 = std::max(0.0f, final_y1);
                final_x2 = std::min(static_cast<float>(img_width), final_x2);
                final_y2 = std::min(static_cast<float>(img_height), final_y2);

                MatchResult res;
                res.x1 = static_cast<int>(final_x1);
                res.y1 = static_cast<int>(final_y1);
                res.x2 = static_cast<int>(final_x2);
                res.y2 = static_cast<int>(final_y2);
                res.confidence = confidence;
                res.classId = class_id;
                matchResults.push_back(res);
            }
        }

        // std::cout << "总计检测到 " << detection_count << " 个目标" << std::endl;
        // std::cout << "=================" << std::endl;
    }

    // cv::imshow("ONNX 推理结果", display_image);
    // cv::waitKey(0);
    return matchResults;
}

std::vector<MatchResult> ONNXInferenceEngine::inference(cv::Mat image)
{
    try {
        if (image.empty())
        {
            LogError("ONNX推理输入图像为空");
            throw std::runtime_error("输入图像为空");
        }

        cv::Mat processed_image = preprocessImage(image, get_input_shapes()[0]);
        std::vector<float> input_data = prepareInputTensor(processed_image, get_input_shapes()[0]);
        std::vector<float> outputs = runInference(input_data);
        return visualizeResults(image, outputs, get_input_shapes()[0]);

    } catch (const std::exception& e) {
        // 返回空结果而不是抛出异常，让调用者处理
        std::string error_msg = "ONNX推理错误: " + std::string(e.what());
        LogError(error_msg);
        return std::vector<MatchResult>();
    } catch (...) {
        LogError("ONNX推理发生未知错误");
        return std::vector<MatchResult>();
    }
}
