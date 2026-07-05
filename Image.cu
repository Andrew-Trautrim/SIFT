
#include <cuda_runtime.h>
#include <stdexcept>

#include "Image.cuh"

Image::Image(int width, int height)
    : width(width), height(height)
{
    float *ptr = nullptr;

    cudaError_t err = cudaMalloc(&ptr, width * height * sizeof(float));
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));

    data = std::shared_ptr<float>(
        ptr,
        [](float *p)
        {
            if (p)
                cudaFree(p);
        });
}

Image::Image(int width, int height, float *host_data)
    : width(width), height(height)
{
    float *ptr = nullptr;

    cudaError_t err = cudaMalloc(&ptr, width * height * sizeof(float));
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));

    data = std::shared_ptr<float>(
        ptr,
        [](float *p)
        {
            if (p)
                cudaFree(p);
        });

    cudaMemcpy(data.get(), host_data, width * height * sizeof(float), cudaMemcpyHostToDevice);
}