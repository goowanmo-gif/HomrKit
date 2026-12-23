// Port of homr/bounding_boxes.py
#pragma once

#include "homr/common.hpp"

namespace homr {

struct RRect {
    double cx = 0, cy = 0, w = 0, h = 0, angle = 0;
    bool operator==(const RRect& o) const {
        return cx == o.cx && cy == o.cy && w == o.w && h == o.h && angle == o.angle;
    }
    cv::RotatedRect cv() const {
        return cv::RotatedRect(cv::Point2f((float)cx, (float)cy), cv::Size2f((float)w, (float)h), (float)angle);
    }
    static RRect from(const cv::RotatedRect& r) {
        return RRect{r.center.x, r.center.y, r.size.width, r.size.height, r.angle};
    }
};

using Contour = std::vector<cv::Point>;

// cv2.boxPoints(box).astype(np.int64)
Contour box_points_int(const RRect& box);

// Anything with a polygon, a center and axes for the fast touch test.
struct PolygonShape {
    Contour polygon;
    double shape_cx = 0, shape_cy = 0, shape_major = 0;
};

bool do_polygons_overlap(const Contour& a, const Contour& b);

// Axis aligned box (x1, y1, x2, y2)
struct BoundingBox : PolygonShape {
    double x1 = 0, y1 = 0, x2 = 0, y2 = 0;
    Contour contours;
    int debug_id = 0;
    std::pair<double, double> center;
    std::pair<double, double> size;
    BoundingBox() = default;
    BoundingBox(double x1, double y1, double x2, double y2, Contour contours, int debug_id = 0);
    cv::Mat extract(const cv::Mat& img) const;
    BoundingBox increase_size_in_each_dimension(int increase, int img_h, int img_w) const;
};

enum class BoxKind { Rotated, Ellipse };

struct AngledBoundingBox : PolygonShape {
    BoxKind kind = BoxKind::Rotated;
    RRect box;
    Contour contours;
    int debug_id = 0;
    std::pair<double, double> center;
    std::pair<double, double> size;
    double angle = 0;
    std::pair<double, double> top_left, bottom_left, top_right, bottom_right;

    AngledBoundingBox() = default;
    // Normalizes the angle like the Python constructor. Polygon is computed from kind.
    AngledBoundingBox(BoxKind kind, const RRect& box, Contour contours, int debug_id = 0);

    bool is_overlapping(const PolygonShape& other) const;
    template <typename T>
    bool is_overlapping_with_any(const std::vector<T>& others) const {
        for (auto& o : others)
            if (is_overlapping(o)) return true;
        return false;
    }
    bool can_shapes_possibly_touch(const PolygonShape& other) const;
    bool operator==(const AngledBoundingBox& o) const { return box == o.box; }

    // RotatedBoundingBox methods
    bool is_intersecting(const AngledBoundingBox& other) const;
    AngledBoundingBox ensure_min_dimension(double min_width, double min_height) const;
    AngledBoundingBox make_box_thicker(double thickness) const;
    AngledBoundingBox move_to_x_horizontal_by(double x_delta) const;
    AngledBoundingBox make_box_taller(double thickness) const;
    AngledBoundingBox make_box_taller_keep_center(int thickness) const;
    double get_center_extrapolated(double x) const;
    bool is_overlapping_extrapolated(const AngledBoundingBox& other, double unit_size) const;
};

using RotatedBoundingBox = AngledBoundingBox;
using BoundingEllipse = AngledBoundingBox;

inline RotatedBoundingBox make_rotated(const RRect& r, Contour c, int id = 0) {
    return AngledBoundingBox(BoxKind::Rotated, r, std::move(c), id);
}
inline BoundingEllipse make_ellipse(const RRect& r, Contour c, int id = 0) {
    return AngledBoundingBox(BoxKind::Ellipse, r, std::move(c), id);
}

struct SizeLimit {
    double w, h;
};

std::vector<RotatedBoundingBox> create_rotated_bounding_boxes(
    const cv::Mat& img, bool skip_merging = false, std::optional<SizeLimit> min_size = std::nullopt,
    std::optional<SizeLimit> max_size = std::nullopt, std::optional<int> thicken_boxes = std::nullopt);

RotatedBoundingBox create_rotated_bounding_box(const Contour& contour, int debug_id);

std::vector<RotatedBoundingBox> create_lines(const cv::Mat& img, int threshold = 100,
                                             int min_line_length = 100, int max_line_gap = 10,
                                             bool skip_merging = false);

std::vector<BoundingEllipse> create_bounding_ellipses(const cv::Mat& img, bool skip_merging = false,
                                                      std::optional<SizeLimit> min_size = std::nullopt,
                                                      std::optional<SizeLimit> max_size = std::nullopt);

std::vector<std::vector<int>> merge_overlaying_bounding_boxes(const std::vector<AngledBoundingBox>& boxes);

// image_utils.py
cv::Mat crop_image(const cv::Mat& image, double x1, double y1, double x2, double y2);
cv::Mat crop_image_and_return_new_top(const cv::Mat& image, double x1, double y1, double x2, double y2,
                                      cv::Point* new_top);

// findContours wrapper returning contours like cv2 in Python
std::vector<Contour> find_contours(const cv::Mat& img, int mode, int method);

}  // namespace homr
