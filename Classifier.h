#include <onnxruntime_cxx_api.h>
#include <string>
#include <vector>
#include <utility>

#include "SoftmaxLogic.h"

#define IMGSIZE 28

class ClassifierDigits{
    private:
        Ort::Env env_;
        Ort::Session session_;
        Ort::AllocatorWithDefaultOptions allocator_;
        std::string input_name_;
        std::string output_name_;
    public:
    ClassifierDigits(const std::string& path_model);
    std::pair<int, float> Classify(std::vector<float>& input_tensor);

};