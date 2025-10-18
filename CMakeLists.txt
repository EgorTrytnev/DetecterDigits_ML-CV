cmake_minimum_required(VERSION 3.16)
project(MyOnnxProject LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_OSX_ARCHITECTURES arm64)

set(OpenCV_DIR "/opt/homebrew/opt/opencv/lib/cmake/opencv4")
find_package(OpenCV REQUIRED CONFIG)

set(ONNX_RUNTIME_DIR "${CMAKE_SOURCE_DIR}/../../onnxruntime-osx-arm64-1.22.0")
set(ONNX_INCLUDE_DIR "${ONNX_RUNTIME_DIR}/include")
set(ONNX_LIB_DIR     "${ONNX_RUNTIME_DIR}/lib")
find_library(ONNX_RUNTIME_LIB NAMES onnxruntime HINTS "${ONNX_LIB_DIR}" REQUIRED)

add_executable(display_image
    Classifier.cpp
    ConverterImage.cpp
    SoftmaxLogic.cc
    main.cpp
)

target_include_directories(display_image PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${ONNX_INCLUDE_DIR}
)

target_link_libraries(display_image PRIVATE ${OpenCV_LIBS} ${ONNX_RUNTIME_LIB})

set_target_properties(display_image PROPERTIES
  BUILD_RPATH "/opt/homebrew/lib;${ONNX_LIB_DIR}"
)
