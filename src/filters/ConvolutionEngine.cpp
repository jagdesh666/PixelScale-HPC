#include "filters/ConvolutionEngine.hpp"
#include <algorithm>
#include <cmath>

namespace pixelscale {

static inline uint8_t clamp_to_uint8(float val) {
    return static_cast<uint8_t>(std::clamp(std::round(val), 0.0f, 255.0f));
}

void SequentialConvolutionEngine::convolve2D(const ImageBuffer& src, ImageBuffer& dst,
                                            const Kernel2D& kernel, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    const int r = kernel.radius;

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            for (int c = 0; c < src.channels; ++c) {
                float sum = 0.0f;
                for (int ky = -r; ky <= r; ++ky) {
                    int sample_y = BorderPolicy::get_coordinate(y + ky, src.height, border);
                    for (int kx = -r; kx <= r; ++kx) {
                        int sample_x = BorderPolicy::get_coordinate(x + kx, src.width, border);

                        float weight = kernel.at(kx, ky);
                        if (sample_x >= 0 && sample_y >= 0) {
                            sum += static_cast<float>(src.at(sample_x, sample_y, c)) * weight;
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum);
            }
        }
    }
}

void SequentialConvolutionEngine::convolveSeparable(const ImageBuffer& src, ImageBuffer& dst,
                                                   const Kernel1D& kx, const Kernel1D& ky, BorderMode border) {
    int w = src.width;
    int h = src.height;
    int ch = src.channels;

    std::vector<float> temp_horizontal(static_cast<size_t>(w) * h * ch, 0.0f);
    dst.allocate(w, h, ch);

    const int rx = kx.radius;
    const int ry = ky.radius;

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int k = -rx; k <= rx; ++k) {
                    int sx = BorderPolicy::get_coordinate(x + k, w, border);
                    if (sx >= 0) {
                        sum += static_cast<float>(src.at(sx, y, c)) * kx.at(k);
                    }
                }
                temp_horizontal[(static_cast<size_t>(y) * w + x) * ch + c] = sum;
            }
        }
    }

    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            for (int c = 0; c < ch; ++c) {
                float sum = 0.0f;
                for (int k = -ry; k <= ry; ++k) {
                    int sy = BorderPolicy::get_coordinate(y + k, h, border);
                    if (sy >= 0) {
                        sum += temp_horizontal[(static_cast<size_t>(sy) * w + x) * ch + c] * ky.at(k);
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum);
            }
        }
    }
}

void SequentialConvolutionEngine::sobel(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D kx = KernelFactory::create_sobel_x();
    Kernel2D ky = KernelFactory::create_sobel_y();

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            for (int c = 0; c < src.channels; ++c) {
                float gx = 0.0f;
                float gy = 0.0f;

                for (int ky_idx = -1; ky_idx <= 1; ++ky_idx) {
                    int sy = BorderPolicy::get_coordinate(y + ky_idx, src.height, border);
                    for (int kx_idx = -1; kx_idx <= 1; ++kx_idx) {
                        int sx = BorderPolicy::get_coordinate(x + kx_idx, src.width, border);
                        if (sx >= 0 && sy >= 0) {
                            float val = static_cast<float>(src.at(sx, sy, c));
                            gx += val * kx.at(kx_idx, ky_idx);
                            gy += val * ky.at(kx_idx, ky_idx);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(std::sqrt(gx * gx + gy * gy));
            }
        }
    }
}

void SequentialConvolutionEngine::laplacian(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D k = KernelFactory::create_laplacian();

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            for (int c = 0; c < src.channels; ++c) {
                float sum = 0.0f;
                for (int ky = -1; ky <= 1; ++ky) {
                    int sy = BorderPolicy::get_coordinate(y + ky, src.height, border);
                    for (int kx = -1; kx <= 1; ++kx) {
                        int sx = BorderPolicy::get_coordinate(x + kx, src.width, border);
                        if (sx >= 0 && sy >= 0) {
                            sum += static_cast<float>(src.at(sx, sy, c)) * k.at(kx, ky);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(std::abs(sum));
            }
        }
    }
}

void SequentialConvolutionEngine::sharpen(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    Kernel2D k = KernelFactory::create_sharpen();
    convolve2D(src, dst, k, border);
}

void SequentialConvolutionEngine::emboss(const ImageBuffer& src, ImageBuffer& dst, BorderMode border) {
    dst.allocate(src.width, src.height, src.channels);
    Kernel2D k = KernelFactory::create_emboss();

    for (int y = 0; y < src.height; ++y) {
        for (int x = 0; x < src.width; ++x) {
            for (int c = 0; c < src.channels; ++c) {
                float sum = 0.0f;
                for (int ky = -1; ky <= 1; ++ky) {
                    int sy = BorderPolicy::get_coordinate(y + ky, src.height, border);
                    for (int kx = -1; kx <= 1; ++kx) {
                        int sx = BorderPolicy::get_coordinate(x + kx, src.width, border);
                        if (sx >= 0 && sy >= 0) {
                            sum += static_cast<float>(src.at(sx, sy, c)) * k.at(kx, ky);
                        }
                    }
                }
                dst.at(x, y, c) = clamp_to_uint8(sum + 128.0f);
            }
        }
    }
}

} // namespace pixelscale
