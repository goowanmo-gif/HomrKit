// homr C++ port: public entry point. Based on homr (https://github.com/liebharc/homr),
// licensed under AGPL-3.0 with the homr app permission (see LICENSE and LICENSE_EXCEPTION.md).
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "homr/vocabulary.hpp"

namespace homr {

struct NoStaffDetectedError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// Port of homr.resize (PIL bicubic resize to a width of 1920)
cv::Mat resize_image(const cv::Mat& image);
// Port of homr.autocrop.autocrop_with_offset. top_left receives the crop corner.
cv::Mat autocrop_with_offset(const cv::Mat& bgr, cv::Point& top_left);

// Recognizes one page (BGR, 8 bit) and returns the staffs as tokens.
std::vector<std::vector<EncodedSymbol>> read_page(const cv::Mat& bgr);

// Recognizes one page (BGR, 8 bit) and returns MusicXML.
std::string recognize_page(const cv::Mat& bgr, const std::string& title = "");

std::string generate_music_xml(const std::vector<std::vector<EncodedSymbol>>& staffs, const std::string& title);

}  // namespace homr
