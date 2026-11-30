#include "core/ImageBuffer.hpp"
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <iostream>

namespace pixelscale {

ImageBuffer::ImageBuffer(int w, int h, int c) {
    allocate(w, h, c);
}

void ImageBuffer::allocate(int w, int h, int c) {
    if (w <= 0 || h <= 0 || (c != 1 && c != 3)) {
        throw std::invalid_argument("Invalid ImageBuffer dimensions or channels.");
    }
    width = w;
    height = h;
    channels = c;
    data.assign(static_cast<size_t>(w) * h * c, 0);
}

ImageBuffer ImageBuffer::from_cv_mat(const cv::Mat& mat) {
    if (mat.empty()) {
        throw std::runtime_error("Cannot create ImageBuffer from empty cv::Mat");
    }
    cv::Mat contiguous_mat = mat.isContinuous() ? mat : mat.clone();
    int c = contiguous_mat.channels();
    ImageBuffer buf(contiguous_mat.cols, contiguous_mat.rows, c);
    std::memcpy(buf.data.data(), contiguous_mat.data, buf.total_bytes());
    return buf;
}

cv::Mat ImageBuffer::to_cv_mat() const {
    int cv_type = (channels == 1) ? CV_8UC1 : CV_8UC3;
    cv::Mat mat(height, width, cv_type);
    std::memcpy(mat.data, data.data(), total_bytes());
    return mat;
}

ImageBuffer ImageBuffer::load(const std::string& filepath, bool grayscale) {
    int flags = grayscale ? cv::IMREAD_GRAYSCALE : cv::IMREAD_COLOR;
    cv::Mat mat = cv::imread(filepath, flags);
    if (mat.empty()) {
        throw std::runtime_error("Failed to load image from: " + filepath);
    }
    return from_cv_mat(mat);
}

void ImageBuffer::save(const std::string& filepath) const {
    cv::Mat mat = to_cv_mat();
    if (!cv::imwrite(filepath, mat)) {
        throw std::runtime_error("Failed to save image to: " + filepath);
    }
}

} // namespace pixelscale
