#include <cuda_runtime.h>
#include <curand_kernel.h>

namespace Kernels
{
    __host__ void convolve(
        float *kernel,
        int kernel_width,
        int kernel_height,
        float *image,
        int image_width,
        int image_height,
        float *result);

    __host__ void down_sample(
        float *image,
        int width,
        int height,
        float *result);
}