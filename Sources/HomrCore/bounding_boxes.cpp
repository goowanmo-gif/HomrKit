// Port of homr/bounding_boxes.py and homr/image_utils.py
#include "homr/bounding_boxes.hpp"

#include <opencv2/imgproc.hpp>

namespace homr {

Contour box_points_int(const RRect& box) {
    cv::Point2f pts[4];
    box.cv().points(pts);
    Contour out;
    for (auto& p : pts) out.emplace_back((int)p.x, (int)p.y);  // astype(int64) truncates
    return out;
}

static std::vector<cv::Point2f> to_f(const Contour& c) {
    std::vector<cv::Point2f> r;
    r.reserve(c.size());
    for (auto& p : c) r.emplace_back((float)p.x, (float)p.y);
    return r;
}

bool do_polygons_overlap(const Contour& poly1, const Contour& poly2) {
    std::vector<cv::Point2f> inter;
    float area = cv::intersectConvexConvex(to_f(poly1), to_f(poly2), inter);
    if (area > 0) return true;
    for (auto& p : poly1)
        if (cv::pointPolygonTest(poly2, cv::Point2f((float)p.x, (float)p.y), false) >= 0) return true;
    for (auto& p : poly2)
        if (cv::pointPolygonTest(poly1, cv::Point2f((float)p.x, (float)p.y), false) >= 0) return true;
    return false;
}

BoundingBox::BoundingBox(double x1_, double y1_, double x2_, double y2_, Contour c, int id)
    : x1(x1_), y1(y1_), x2(x2_), y2(y2_), contours(std::move(c)), debug_id(id) {
    center = {(x1 + x2) / 2, (y1 + y2) / 2};
    size = {x2 - x1, y2 - y1};
    polygon = box_points_int(RRect{center.first, center.second, size.first, size.second, 0});
    shape_cx = center.first;
    shape_cy = center.second;
    shape_major = std::max(size.first, size.second);
}

cv::Mat BoundingBox::extract(const cv::Mat& img) const { return crop_image(img, x1, y1, x2 + 1, y2 + 1); }

BoundingBox BoundingBox::increase_size_in_each_dimension(int inc, int img_h, int img_w) const {
    return BoundingBox(std::max(x1 - inc, 0.0), std::max(y1 - inc, 0.0), std::min(x2 + inc, (double)img_w),
                       std::min(y2 + inc, (double)img_h), contours, debug_id);
}

AngledBoundingBox::AngledBoundingBox(BoxKind k, const RRect& in, Contour c, int id)
    : kind(k), contours(std::move(c)), debug_id(id) {
    if (k == BoxKind::Rotated) {
        polygon = box_points_int(in);
    } else {
        cv::ellipse2Poly(cv::Point((int)in.cx, (int)in.cy), cv::Size((int)(in.w / 2), (int)(in.h / 2)),
                         (int)in.angle, 0, 360, 1, polygon);
    }
    double a = in.angle;
    if (a > 135) {
        box = RRect{in.cx, in.cy, in.w, in.h, a - 180};
    } else if (a < -135) {
        box = RRect{in.cx, in.cy, in.w, in.h, a + 180};
    } else if (a > 45) {
        box = RRect{in.cx, in.cy, in.h, in.w, a - 90};
    } else if (a < -45) {
        box = RRect{in.cx, in.cy, in.h, in.w, a + 90};
    } else {
        box = in;
    }
    center = {box.cx, box.cy};
    size = {box.w, box.h};
    angle = box.angle;
    double hw = box.w / 2, hh = box.h / 2;
    top_left = {box.cx - hw, box.cy - hh};
    bottom_left = {box.cx - hw, box.cy + hh};
    top_right = {box.cx + hw, box.cy - hh};
    bottom_right = {box.cx + hw, box.cy + hh};
    shape_cx = box.cx;
    shape_cy = box.cy;
    shape_major = std::max(box.w, box.h);
}

bool AngledBoundingBox::can_shapes_possibly_touch(const PolygonShape& other) const {
    double major1 = std::max(box.w, box.h);
    double dx = box.cx - other.shape_cx, dy = box.cy - other.shape_cy;
    double distance = std::pow(dx * dx + dy * dy, 0.5);
    return !(distance > major1 + other.shape_major);
}

bool AngledBoundingBox::is_overlapping(const PolygonShape& other) const {
    if (!can_shapes_possibly_touch(other)) return false;
    return do_polygons_overlap(polygon, other.polygon);
}

bool AngledBoundingBox::is_intersecting(const AngledBoundingBox& other) const {
    if (!can_shapes_possibly_touch(other)) return false;
    std::vector<cv::Point2f> region;
    return cv::rotatedRectangleIntersection(box.cv(), other.box.cv(), region) != cv::INTERSECT_NONE;
}

AngledBoundingBox AngledBoundingBox::ensure_min_dimension(double min_w, double min_h) const {
    return make_rotated(RRect{box.cx, box.cy, std::max(box.w, min_w), std::max(box.h, min_h), box.angle}, contours,
                        debug_id);
}

AngledBoundingBox AngledBoundingBox::make_box_thicker(double t) const {
    if (kind == BoxKind::Rotated) {
        if (t <= 0) return *this;
        return make_rotated(RRect{box.cx, box.cy, box.w + t, box.h + t, box.angle}, contours, debug_id);
    }
    return make_ellipse(RRect{box.cx, box.cy, box.w + t, box.h + t, box.angle}, contours, debug_id);
}

AngledBoundingBox AngledBoundingBox::move_to_x_horizontal_by(double dx) const {
    return make_rotated(RRect{center.first + dx, center.second, box.w, box.h, box.angle}, contours, debug_id);
}

AngledBoundingBox AngledBoundingBox::make_box_taller(double t) const {
    return make_rotated(RRect{box.cx, box.cy, box.w, box.h + t, box.angle}, contours, debug_id);
}

AngledBoundingBox AngledBoundingBox::make_box_taller_keep_center(int t) const {
    return make_rotated(RRect{box.cx, box.cy - floordiv(t, 2), box.w, box.h + t, box.angle}, contours, debug_id);
}

double AngledBoundingBox::get_center_extrapolated(double x) const {
    return (x - box.cx) * std::tan(box.angle / 180 * M_PI) + box.cy;
}

bool AngledBoundingBox::is_overlapping_extrapolated(const AngledBoundingBox& other, double unit_size) const {
    const AngledBoundingBox *left, *right;
    if (box.cx > other.box.cx) {
        left = &other;
        right = this;
    } else {
        left = this;
        right = &other;
    }
    double center_x = (left->center.first + right->center.first) * 0.5;
    double tolerance = unit_size / 3;
    double max_gap = 5 * unit_size;
    if (center_x - left->center.first - floordivf(left->size.first, 2) > max_gap ||
        right->center.first - center_x - floordivf(right->size.first, 2) > max_gap)
        return false;
    double la = std::tan(left->box.angle * M_PI / 180.0);
    double ra = std::tan(right->box.angle * M_PI / 180.0);
    double ly = (center_x - left->box.cx) * la + left->box.cy;
    double ry = (center_x - right->box.cx) * ra + right->box.cy;
    return std::abs(ly - ry) <= tolerance;
}

static bool valid_size(const cv::RotatedRect& r) {
    return !std::isnan(r.size.width) && !std::isnan(r.size.height) && r.size.width > 0 && r.size.height > 0;
}

std::vector<Contour> find_contours(const cv::Mat& img, int mode, int method) {
    std::vector<Contour> contours;
    std::vector<cv::Vec4i> hierarchy;
    cv::Mat copy = img.clone();
    cv::findContours(copy, contours, hierarchy, mode, method);
    return contours;
}

namespace {
struct UnionFind {
    std::vector<int> parent, rank;
    explicit UnionFind(int n) : parent(n), rank(n, 0) { std::iota(parent.begin(), parent.end(), 0); }
    int find(int x) {
        if (parent[x] != x) parent[x] = find(parent[x]);
        return parent[x];
    }
    void unite(int x, int y) {
        int rx = find(x), ry = find(y);
        if (rx == ry) return;
        if (rank[rx] > rank[ry]) parent[ry] = rx;
        else if (rank[rx] < rank[ry]) parent[rx] = ry;
        else {
            parent[ry] = rx;
            rank[rx] += 1;
        }
    }
};
}  // namespace

std::vector<std::vector<int>> merge_overlaying_bounding_boxes(const std::vector<AngledBoundingBox>& boxes) {
    int n = (int)boxes.size();
    UnionFind uf(n);
    std::vector<double> cx(n), cy(n), major(n);
    for (int i = 0; i < n; ++i) {
        cx[i] = boxes[i].box.cx;
        cy[i] = boxes[i].box.cy;
        major[i] = std::max(boxes[i].box.w, boxes[i].box.h);
    }
    for (int i = 0; i < n - 1; ++i) {
        for (int j = i + 1; j < n; ++j) {
            double d = std::hypot(cx[j] - cx[i], cy[j] - cy[i]);
            if (!(d <= major[j] + major[i] + 1)) continue;
            if (uf.find(i) != uf.find(j) && boxes[i].is_overlapping(boxes[j])) uf.unite(i, j);
        }
    }
    // dict insertion order: groups ordered by first appearance of their root
    std::vector<int> order;
    std::vector<std::vector<int>> groups_by_root(n);
    for (int i = 0; i < n; ++i) {
        int r = uf.find(i);
        if (groups_by_root[r].empty()) order.push_back(r);
        groups_by_root[r].push_back(i);
    }
    std::vector<std::vector<int>> out;
    for (int r : order) out.push_back(groups_by_root[r]);
    return out;
}

static Contour concat_contours(const std::vector<AngledBoundingBox>& boxes, const std::vector<int>& group) {
    Contour all;
    for (int i : group) all.insert(all.end(), boxes[i].contours.begin(), boxes[i].contours.end());
    return all;
}

static std::vector<RotatedBoundingBox> box_for_whole_group(const std::vector<AngledBoundingBox>& boxes) {
    std::vector<RotatedBoundingBox> result;
    for (auto& g : merge_overlaying_bounding_boxes(boxes)) {
        Contour c = concat_contours(boxes, g);
        result.push_back(make_rotated(RRect::from(cv::minAreaRect(c)), c));
    }
    return result;
}

std::vector<RotatedBoundingBox> create_rotated_bounding_boxes(const cv::Mat& img, bool skip_merging,
                                                              std::optional<SizeLimit> min_size,
                                                              std::optional<SizeLimit> max_size,
                                                              std::optional<int> thicken) {
    auto contours = find_contours(img, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    std::vector<RotatedBoundingBox> boxes;
    for (int i = 0; i < (int)contours.size(); ++i) {
        auto fit = cv::minAreaRect(contours[i]);
        if (!valid_size(fit)) continue;
        auto box = make_rotated(RRect::from(fit), contours[i], i);
        if (min_size && (box.size.first < min_size->w || box.size.second < min_size->h)) continue;
        if (max_size) {
            if (max_size->w > 0 && box.size.first > max_size->w) continue;
            if (max_size->h > 0 && box.size.second > max_size->h) continue;
        }
        boxes.push_back(std::move(box));
    }
    if (skip_merging) return boxes;
    if (thicken) {
        for (auto& b : boxes) b = b.make_box_thicker(*thicken);
    }
    return box_for_whole_group(boxes);
}

RotatedBoundingBox create_rotated_bounding_box(const Contour& contour, int debug_id) {
    return make_rotated(RRect::from(cv::minAreaRect(contour)), contour, debug_id);
}

std::vector<RotatedBoundingBox> create_lines(const cv::Mat& img, int threshold, int min_line_length,
                                             int max_line_gap, bool skip_merging) {
    std::vector<cv::Vec4i> lines;
    cv::HoughLinesP(img, lines, 1, M_PI / 180, threshold, min_line_length, max_line_gap);
    std::vector<RotatedBoundingBox> boxes;
    for (int i = 0; i < (int)lines.size(); ++i) {
        Contour c{cv::Point(lines[i][0], lines[i][1]), cv::Point(lines[i][2], lines[i][3])};
        auto r = cv::minAreaRect(c);
        if (r.size.width > r.size.height) boxes.push_back(make_rotated(RRect::from(r), c, i));
    }
    if (skip_merging) return boxes;
    return box_for_whole_group(boxes);
}

std::vector<BoundingEllipse> create_bounding_ellipses(const cv::Mat& img, bool skip_merging,
                                                      std::optional<SizeLimit> min_size,
                                                      std::optional<SizeLimit> max_size) {
    auto contours = find_contours(img, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    std::vector<BoundingEllipse> boxes;
    for (int i = 0; i < (int)contours.size(); ++i) {
        if (contours[i].size() < 5) continue;
        auto fit = cv::fitEllipse(contours[i]);
        if (!valid_size(fit)) continue;
        auto box = make_ellipse(RRect::from(fit), contours[i], i);
        if (min_size && (box.size.first < min_size->w || box.size.second < min_size->h)) continue;
        if (max_size && (box.size.first > max_size->w || box.size.second > max_size->h)) continue;
        boxes.push_back(std::move(box));
    }
    if (skip_merging) return boxes;
    std::vector<BoundingEllipse> result;
    for (auto& g : merge_overlaying_bounding_boxes(boxes)) {
        Contour c = concat_contours(boxes, g);
        result.push_back(make_ellipse(RRect::from(cv::minAreaRect(c)), c));
    }
    return result;
}

static int limit(double v, int size) { return std::max(0, std::min(size - 1, (int)pyround_int(v))); }

cv::Mat crop_image_and_return_new_top(const cv::Mat& image, double x1, double y1, double x2, double y2,
                                      cv::Point* new_top) {
    int xa = limit(std::min(x1, x2), image.cols), ya = limit(std::min(y1, y2), image.rows);
    int xb = limit(std::max(x1, x2), image.cols), yb = limit(std::max(y1, y2), image.rows);
    if (new_top) *new_top = cv::Point(xa, ya);
    return image(cv::Range(ya, std::max(ya, yb)), cv::Range(xa, std::max(xa, xb)));
}

cv::Mat crop_image(const cv::Mat& image, double x1, double y1, double x2, double y2) {
    return crop_image_and_return_new_top(image, x1, y1, x2, y2, nullptr);
}

}  // namespace homr
