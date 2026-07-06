#include <map>
#include <string>

#include "Image.cuh"
#include "Kernels.cuh"
#include "Sift.cuh"

const float BASE_SIGMA = 1.6f;
const int BLUR_LEVELS = 3;
const float SIGMA_SCALE = pow(2.0f, 1.0f / BLUR_LEVELS);

struct kernel
{
    int size;
    float *data;
};

std::map<float, kernel> gaussians;

kernel gaussian(float sigma);
float *copyCPUToGPU(float *input, int size);
std::vector<std::vector<Image>> gaussian_pyramid(const Image image, int octaves);
std::vector<Image> blur_sequence(const Image base);
std::vector<std::vector<Image>> difference_of_gaussians(std::vector<std::vector<Image>> pyramid);
std::vector<Image> find_keypoints(std::vector<std::vector<Image>> dogs);
void clearGaussianCache();

void sift(cv::Mat image)
{
    cv::Mat imagef;
    image.convertTo(imagef, CV_32F);

    Image g_image = Image(
        image.cols,
        image.rows,
        reinterpret_cast<float *>(imagef.data));

    // 1. Construct Gaussian pyramid
    std::vector<std::vector<Image>> pyramid = gaussian_pyramid(g_image, 4);

    // 2. Approximate Laplacian with difference of Gaussians
    std::vector<std::vector<Image>> dog = difference_of_gaussians(pyramid);

    // 3. Keypoint identification
    std::vector<Image> keypoints = find_keypoints(dog);

    // 4.

    int i = 0;
    for (const auto &img : keypoints)
    {
        cv::Mat tempf(img.height, img.width, CV_32F);
        cudaMemcpy(
            reinterpret_cast<float *>(tempf.data),
            img.data.get(),
            img.width * img.height * sizeof(float),
            cudaMemcpyDeviceToHost);

        cv::Mat temp;
        tempf.convertTo(temp, image.type());

        cv::imwrite("../Output/" + std::to_string(i) + ".png", temp);
        i++;
    }

    clearGaussianCache();
}

std::vector<std::vector<Image>> gaussian_pyramid(const Image image, int octaves)
{
    std::vector<std::vector<Image>> pyramid;

    Image curr = image;
    for (int octave = 0; octave < octaves; ++octave)
    {
        // Construct series of Gaussian blurs
        std::vector<Image> blurred = blur_sequence(curr);
        pyramid.push_back(blurred);

        if (octave == octaves - 1)
        {
            continue;
        }

        // Down sample to the next octave
        int next_width = curr.width / 2;
        int next_height = curr.height / 2;

        Image next(next_width, next_height);

        Kernels::down_sample(curr.data.get(), curr.width, curr.height, next.data.get());

        curr = next;
    }

    return pyramid;
}

std::vector<Image> blur_sequence(const Image base)
{
    std::vector<Image> blurred;
    blurred.push_back(base);

    Image curr = base;
    for (int i = 0; i < BLUR_LEVELS + 3; ++i)
    {
        Image next(curr.width, curr.height);

        // Apply incremental blur
        float sigma = BASE_SIGMA;
        if (i != 0)
        {
            float sigma_0 = BASE_SIGMA * pow(SIGMA_SCALE, i - 1);
            float sigma_1 = BASE_SIGMA * pow(SIGMA_SCALE, i);

            sigma = std::sqrt((sigma_1 * sigma_1) - (sigma_0 * sigma_0));
        }

        kernel host_g = gaussian(sigma);
        float *g_data = copyCPUToGPU(host_g.data, host_g.size * host_g.size);
        Kernels::convolve(g_data, host_g.size, host_g.size, curr.data.get(), curr.width, curr.height, next.data.get());
        cudaFree(g_data);

        blurred.push_back(next);
        curr = next;
    }

    return blurred;
}

std::vector<std::vector<Image>> difference_of_gaussians(std::vector<std::vector<Image>> pyramid)
{
    std::vector<std::vector<Image>> result;
    for (const auto &octave : pyramid)
    {
        std::vector<Image> dogs;
        for (int i = 1; i < octave.size(); ++i)
        {
            Image dog(octave[i].width, octave[i].height);
            Kernels::difference(
                octave[i].data.get(),
                octave[i - 1].data.get(),
                dog.width,
                dog.height,
                dog.data.get());

            dogs.push_back(dog);
        }

        result.push_back(dogs);
    }

    return result;
}

std::vector<Image> find_keypoints(std::vector<std::vector<Image>> dogs)
{
    std::vector<Image> result;
    for (const auto &octave : dogs)
    {
        Image keypoints(octave[0].width, octave[0].height);
        cudaMemset(keypoints.data.get(), 0.0f, keypoints.width * keypoints.height * sizeof(int));

        for (int i = 1; i < octave.size() - 1; ++i)
        {
            Kernels::detect_extrema(
                octave[i + 1].data.get(),
                octave[i].data.get(),
                octave[i - 1].data.get(),
                octave[i].width,
                octave[i].height,
                keypoints.data.get());
        }

        result.push_back(keypoints);
    }

    return result;
}

kernel gaussian(float sigma)
{
    if (gaussians.count(sigma) == 1)
    {
        return gaussians[sigma];
    }

    int size = 2 * std::ceil(3 * sigma) + 1;

    float *data = (float *)malloc(size * size * sizeof(float));

    int radius = size / 2;
    float sigma2 = sigma * sigma;
    float coefficient = 1.0f / (2.0f * static_cast<float>(M_PI) * sigma2);

    float sum = 0.0f;

    // Construct Gaussian
    for (int y = -radius; y <= radius; ++y)
    {
        for (int x = -radius; x <= radius; ++x)
        {
            float value = coefficient * std::exp(-(x * x + y * y) / (2.0f * sigma2));
            data[(y + radius) * size + (x + radius)] = value;

            sum += value;
        }
    }

    // Normalize
    for (int i = 0; i < size * size; ++i)
    {
        data[i] /= sum;
    }

    // Save result
    kernel result{size, data};
    gaussians[sigma] = result;

    return result;
}

float *copyCPUToGPU(float *input, int size)
{
    float *result;

    // Allocate space on GPU
    cudaMalloc(&result, size * sizeof(float));

    // Copy input to GPU
    cudaMemcpy(result, input, size * sizeof(float), cudaMemcpyHostToDevice);

    return result;
}

void clearGaussianCache()
{
    for (const auto &[key, value] : gaussians)
    {
        free(value.data);
    }

    gaussians.clear();
}