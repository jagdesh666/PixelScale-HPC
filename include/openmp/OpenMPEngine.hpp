#pragma once

#include "core/ImageBuffer.hpp"
#include "core/BorderPolicy.hpp"
#include "filters/Kernel.hpp"

namespace pixelscale {

class OpenMPEngine {
public:
    static void set_num_threads(int num_threads);
    static int get_num_threads();

    static void convolve2D(const ImageBuffer& src, ImageBuffer& dst,
                           const Kernel2D& kernel, BorderMode border);

    static void convolveSeparable(const ImageBuffer& src, ImageBuffer& dst,
                                  const Kernel1D& kx, const Kernel1D& ky, BorderMode border);

    static void sobel(const ImageBuffer& src, ImageBuffer& dst, BorderMode border);
    static void laplacian(const ImageBuffer& src, ImageBuffer& dst, BorderMode border);
    static void sharpen(const ImageBuffer& src, ImageBuffer& dst, BorderMode border);
    static void emboss(const ImageBuffer& src, ImageBuffer& dst, BorderMode border);
};

} // namespace pixelscale
