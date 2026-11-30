#pragma once
#include <vector>
#include <cmath>
#include <stdexcept>

namespace pixelscale {

struct Kernel2D {
    int size = 0;
    int radius = 0;
    std::vector<float> weights;

    inline float at(int kx, int ky) const {
        return weights[(ky + radius) * size + (kx + radius)];
    }
};

struct Kernel1D {
    int size = 0;
    int radius = 0;
    std::vector<float> weights;

    inline float at(int k) const {
        return weights[k + radius];
    }
};

class KernelFactory {
public:
    static Kernel2D create_box_blur(int size);
    static Kernel1D create_gaussian_1d(int size, float sigma);
    static Kernel2D create_gaussian_2d(int size, float sigma);
    static Kernel2D create_sobel_x();
    static Kernel2D create_sobel_y();
    static Kernel2D create_laplacian();
    static Kernel2D create_sharpen();
    static Kernel2D create_emboss();
};

} // namespace pixelscale
