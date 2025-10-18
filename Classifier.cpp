#include "Classifier.h"

ClassifierDigits::ClassifierDigits(const std::string &path_model): env_(ORT_LOGGING_LEVEL_WARNING, "mnist"),
session_(nullptr), allocator_()
{
    Ort::SessionOptions opt;
    session_ = Ort::Session(env_, path_model.c_str(), opt);

    auto in_name = session_.GetInputNameAllocated(0, allocator_);
    auto out_name = session_.GetOutputNameAllocated(0, allocator_);
    input_name_ = in_name.get();
    output_name_ = out_name.get();
}

std::pair<int, float> ClassifierDigits::Classify(std::vector<float>& input_tensor)
{
    if(input_tensor.size() != IMGSIZE * IMGSIZE)
        throw std::runtime_error("Image size incorrect");
    
    const std::array<int64_t, 4> in_shape{1, 1, IMGSIZE, IMGSIZE};
    auto mem = Ort::MemoryInfo::CreateCpu(OrtDeviceAllocator, OrtMemTypeCPU);

    Ort::Value input = Ort::Value::CreateTensor<float>(
        mem,
        const_cast<float*>(input_tensor.data()),
        input_tensor.size(),
        in_shape.data(),
        in_shape.size()
    );
    const char* in_names[] = {input_name_.c_str()};
    const char* out_names[] = {output_name_.c_str()};

    std::vector<float> logits(10, 0.0f);
    const std::array<int64_t, 2> out_shape{1, 10};
    Ort::Value output = Ort::Value::CreateTensor<float>(
        mem,
        logits.data(),
        logits.size(),
        out_shape.data(),
        out_shape.size()
    );

    session_.Run(Ort::RunOptions{}, in_names, &input, 1, out_names, &output, 1);

    softmax(logits);
    int predRet = static_cast<int>(std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    float prob = *std::max_element(logits.begin(), logits.end());
    return {predRet, prob};
}
