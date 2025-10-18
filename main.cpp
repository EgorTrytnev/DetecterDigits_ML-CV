#include "SoftmaxLogic.h"
#include "ConverterImage.h"
#include "Classifier.h"
#include <utility>

class LogDuration {
public:
    LogDuration(std::string id) : id_(std::move(id)) {}
    ~LogDuration() {
        const auto end_time = std::chrono::steady_clock::now();
        const auto dur = end_time - start_time_;
        std::cout << id_ << ": operation time: "
                  << std::chrono::duration_cast<std::chrono::milliseconds>(dur).count()
                  << " ms" << std::endl;
    }
private:
    const std::string id_;
    const std::chrono::steady_clock::time_point start_time_ = std::chrono::steady_clock::now();
};

int main(int argc, char** argv){

    if(argc < 2){
        std::cerr << "Need more arg" << std::endl;
    }
    
    const std::string model_path = argv[1];

    ClassifierDigits model = ClassifierDigits(model_path);

    cv::VideoCapture vid_capture(0);

    while (vid_capture.isOpened())
    {
        cv::Mat image, O;
        bool isSuccess = vid_capture.read(image);
        if(!isSuccess){
            std::cout << "Stream disconnected" << std::endl;
            break;
        }
        else{
            
            std::vector<float> myImageTensor = load_image_to_tensor(image, 28);


            auto [predNumb, prob] = model.Classify(myImageTensor);
            if(prob > 0.7){
                std::cout << "Predict num: " << predNumb << std::endl;
                std::cout << "Probobility num: " << prob << std::endl;
            }
            
            
        }
    }


    return 0;
}