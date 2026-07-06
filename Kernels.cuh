#include <cuda_runtime.h>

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

    __host__ void difference(
        float *image_1,
        float *image_2,
        int width,
        int height,
        float *result);

    __host__ void detect_extrema(
        float *image_1,
        float *image_2,
        float *image_3,
        int width,
        int height,
        float *result);
}