cmake_minimum_required(VERSION 3.18)

project(Sift LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)
find_package(OpenCV REQUIRED)

add_executable(Sift
    Main.cu
    Kernels.cu
    Sift.cu
    Image.cpp
)

target_include_directories(Sift PRIVATE
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(Sift PRIVATE
    CUDA::cudart
    ${OpenCV_LIBS}
)