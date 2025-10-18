#include <opencv2/opencv.hpp>
#include <iostream>

std::vector<float> load_image_to_tensor(const cv::Mat image, int sizeImage, bool invert = false);