// Port of homr/staff_detection.py and homr/find_peaks.py
#pragma once

#include "homr/model.hpp"

namespace homr {

cv::Mat prepare_staff_image(const cv::Mat& img);
cv::Mat make_lines_stronger(const cv::Mat& img, cv::Size kernel_size);

std::vector<RotatedBoundingBox> break_wide_fragments(const std::vector<RotatedBoundingBox>& fragments,
                                                     int limit = 100);

std::optional<double> estimate_unit_size_from_clefs(const std::vector<RotatedBoundingBox>& staff_fragments,
                                                     const std::vector<RotatedBoundingBox>& clefs_keys);

std::vector<StaffPtr> detect_staff(const cv::Mat& image, const std::vector<RotatedBoundingBox>& staff_fragments,
                                   const std::vector<RotatedBoundingBox>& clefs_keys,
                                   const std::vector<RotatedBoundingBox>& likely_bar_or_rests_lines,
                                   const cv::Mat* symbols);

std::vector<int> find_peaks(const std::vector<double>& x, std::optional<double> height,
                            std::optional<double> distance, std::optional<double> prominence);

std::vector<std::vector<int>> find_horizontal_lines(const cv::Mat& image, double unit_size,
                                                    double line_threshold = 0.0);

}  // namespace homr
