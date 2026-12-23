// Port of homr/bar_line_detection.py and homr/note_detection.py
#pragma once

#include "homr/model.hpp"

namespace homr {

cv::Mat prepare_bar_line_image(const cv::Mat& image);
std::vector<RotatedBoundingBox> detect_bar_lines(const std::vector<RotatedBoundingBox>& bar_lines, double unit_size);
void add_bar_lines_to_staffs(const std::vector<StaffPtr>& staffs, const std::vector<RotatedBoundingBox>& bar_lines);

struct NoteheadWithStem {
    BoundingEllipse notehead;
    std::optional<RotatedBoundingBox> stem;
    std::optional<StemDirection> stem_direction;
};

std::vector<NoteheadWithStem> combine_noteheads_with_stems(std::vector<BoundingEllipse> noteheads,
                                                           const std::vector<RotatedBoundingBox>& stems);
std::vector<std::shared_ptr<Note>> add_notes_to_staffs(const std::vector<StaffPtr>& staffs,
                                                       const std::vector<NoteheadWithStem>& noteheads,
                                                       const cv::Mat& notehead_pred);

// numpy style slice of rows/cols (negative start counts from the end, clamps)
cv::Mat np_slice(const cv::Mat& m, long y0, long y1, long x0, long x1);

}  // namespace homr
