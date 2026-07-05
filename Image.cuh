#include <memory>

class Image
{
public:
    int width = 0;
    int height = 0;
    std::shared_ptr<float> data;

    Image() = default;
    Image(int width, int height);
    Image(int width, int height, float *host_data);
};