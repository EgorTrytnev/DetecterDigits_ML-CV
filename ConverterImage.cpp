#include "ConverterImage.h"

std::vector<float> load_image_to_tensor(const cv::Mat image, int sizeImage, bool invert)
{
  if (image.empty()) throw std::runtime_error("Failed to read image ");

  cv::Mat resized;
  cv::resize(image, resized, cv::Size(sizeImage, sizeImage), 0, 0, cv::INTER_AREA);
  cv::cvtColor(resized, resized, cv::COLOR_BGR2GRAY);

    cv::imshow("Frame", resized);
    int key = cv::waitKey(20);


  std::vector<float> tensor;
  tensor.resize(sizeImage * sizeImage);

  for (int y = 0; y < sizeImage; ++y) {
    const uint8_t* row = resized.ptr<uint8_t>(y);
    for (int x = 0; x < sizeImage; ++x) {
      float v = static_cast<float>(row[x]) / 255.0f;
      if (invert) v = 1.0f - v;
      tensor[y * sizeImage + x] = v;
    }
  }
  return tensor;
}
