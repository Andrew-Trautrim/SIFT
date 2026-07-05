
class Image
{
public:
    int width;
    int height;
    float *data;

    Image(int width, int height, float *data) : width(width), height(height), data(data)
    {
    }
};