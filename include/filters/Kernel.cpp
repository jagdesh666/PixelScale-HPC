#include "filters/Kernel.hpp"

namespace pixelscale {

Kernel2D KernelFactory::create_box_blur(int size) {
    if (size % 2 == 0 || size < 1) {
        throw std::invalid_argument("Kernel size must be positive odd integer.");
    }
    Kernel2D k;
    k.size = size;
    k.radius = size / 2;
    float weight = 1.0f / static_cast<float>(size * size);
    k.weights.assign(size * size, weight);
    return k;
}

Kernel1D KernelFactory::create_gaussian_1d(int size, float sigma) {
    if (size % 2 == 0 || size < 1) {
        throw std::invalid_argument("Kernel size must be positive odd integer.");
    }
    Kernel1D k;
    k.size = size;
    k.radius = size / 2;
    k.weights.resize(size);

    float sum = 0.0f;
    for (int i = -k.radius; i <= k.radius; ++i) {
        float val = std::exp(-(i * i) / (2.0f * sigma * sigma));
        k.weights[i + k.radius] = val;
        sum += val;
    }
    // Normalize to prevent brightness drift
    for (float& w : k.weights) {
        w /= sum;
    }
    return k;
}

Kernel2D KernelFactory::create_gaussian_2d(int size, float sigma) {
    if (size % 2 == 0 || size < 1) {
        throw std::invalid_argument("Kernel size must be positive odd integer.");
    }
    Kernel2D k;
    k.size = size;
    k.radius = size / 2;
    k.weights.resize(size * size);

    float sum = 0.0f;
    for (int y = -k.radius; y <= k.radius; ++y) {
        for (int x = -k.radius; x <= k.radius; ++x) {
            float val = std::exp(-(x * x + y * y) / (2.0f * sigma * sigma));
            k.weights[(y + k.radius) * size + (x + k.radius)] = val;
            sum += val;
        }
    }
    for (float& w : k.weights) {
        w /= sum;
    }
    return k;
}

Kernel2D KernelFactory::create_sobel_x() {
    return Kernel2D{3, 1, {
        -1.0f,  0.0f,  1.0f,
        -2.0f,  0.0f,  2.0f,
        -1.0f,  0.0f,  1.0f
    }};
}

Kernel2D KernelFactory::create_sobel_y() {
    return Kernel2D{3, 1, {
        -1.0f, -2.0f, -1.0f,
         0.0f,  0.0f,  0.0f,
         1.0f,  2.0f,  1.0f
    }};
}

Kernel2D KernelFactory::create_laplacian() {
    return Kernel2D{3, 1, {
         0.0f,  1.0f,  0.0f,
         1.0f, -4.0f,  1.0f,
         0.0f,  1.0f,  0.0f
    }};
}

Kernel2D KernelFactory::create_sharpen() {
    return Kernel2D{3, 1, {
         0.0f, -1.0f,  0.0f,
        -1.0f,  5.0f, -1.0f,
         0.0f, -1.0f,  0.0f
    }};
}

Kernel2D KernelFactory::create_emboss() {
    return Kernel2D{3, 1, {
        -2.0f, -1.0f,  0.0f,
        -1.0f,  1.0f,  1.0f,
         0.0f,  1.0f,  2.0f
    }};
}

} // namespace pixelscale