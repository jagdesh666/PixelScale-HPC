#pragma once
#include <vector>
#include <string>
#include <cstdint>
#include <stdexcept>
#include <cstring>
#include <opencv2/core.hpp>

namespace pixelscale {

class ImageBuffer {
public:
    int width = 0;
    int height = 0;
    int channels = 0;
    std::vector<uint8_t> data;

    ImageBuffer() = default;
    ImageBuffer(int w, int h, int c);

    void allocate(int w, int h, int c);

    inline uint8_t& at(int x, int y, int c) {
        return data[(static_cast<size_t>(y) * width + x) * channels + c];
    }

    inline const uint8_t& at(int x, int y, int c) const {
        return data[(static_cast<size_t>(y) * width + x) * channels + c];
    }

    uint8_t* raw_ptr() { return data.data(); }
    const uint8_t* raw_ptr() const { return data.data(); }
    size_t total_bytes() const { return data.size(); }

    static ImageBuffer from_cv_mat(const cv::Mat& mat);
    cv::Mat to_cv_mat() const;

    static ImageBuffer load(const std::string& filepath, bool grayscale = false);
    void save(const std::string& filepath) const;
};

} // namespace pixelscale
