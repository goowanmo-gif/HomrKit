// Port of homr/bar_line_detection.py and homr/note_detection.py
#include "homr/notes_bars.hpp"

#include <array>

#include <opencv2/imgproc.hpp>

namespace homr {

static std::pair<long, long> norm_slice(long a, long b, long n) {
    if (a < 0) a = std::max(0L, a + n);
    if (b < 0) b = std::max(0L, b + n);
    a = std::min(a, n);
    b = std::min(b, n);
    if (b < a) b = a;
    return {a, b};
}

cv::Mat np_slice(const cv::Mat& m, long y0, long y1, long x0, long x1) {
    auto [ya, yb] = norm_slice(y0, y1, m.rows);
    auto [xa, xb] = norm_slice(x0, x1, m.cols);
    return m(cv::Range((int)ya, (int)yb), cv::Range((int)xa, (int)xb));
}

cv::Mat prepare_bar_line_image(const cv::Mat& image) {
    cv::Mat r;
    cv::dilate(image, r, cv::Mat::ones(5, 3, CV_8U));
    return r;
}

std::vector<RotatedBoundingBox> detect_bar_lines(const std::vector<RotatedBoundingBox>& bars, double unit) {
    std::vector<RotatedBoundingBox> r;
    for (auto& b : bars) {
        if (b.size.second < constants::bar_line_min_height(unit)) continue;
        if (b.size.first > constants::bar_line_max_width(unit)) continue;
        r.push_back(b);
    }
    return r;
}

void add_bar_lines_to_staffs(const std::vector<StaffPtr>& staffs, const std::vector<RotatedBoundingBox>& bars) {
    for (auto& bar : bars) {
        cv::Point2f pts[4];
        bar.box.cv().points(pts);
        float sx = 0, top = 1e30f, bottom = -1e30f;
        for (auto& p : pts) {
            sx += p.x;
            top = std::min(top, p.y);
            bottom = std::max(bottom, p.y);
        }
        double x = (double)(sx / 4.0f);
        for (auto& staff : staffs) {
            auto point = staff->get_at(x);
            if (!point) continue;
            double unit = (point->y.back() - point->y.front()) / (point->y.size() - 1);
            if (top <= point->y.front() + 0.5 * unit && bottom >= point->y.back() - 0.5 * unit) {
                double middle = (point->y.front() + point->y.back()) / 2;
                staff->add_symbol(std::make_shared<BarLine>(bar, Point2{x, middle}));
            }
        }
    }
}

using IRect = std::array<long, 4>;

static IRect adjust_bbox(const IRect& b, const cv::Mat& noteheads) {
    cv::Mat region = np_slice(noteheads, b[1], b[3], b[0], b[2]);
    long top = -1, bottom = -1;
    for (int y = 0; y < region.rows; ++y)
        if (cv::countNonZero(region.row(y)) > 0) {
            if (top < 0) top = y;
            bottom = y;
        }
    if (top < 0) return b;
    return IRect{b[0], top + b[1] - 1, b[2], bottom + b[1] + 1};
}

static std::pair<long, long> get_center(const IRect& b) {
    return {pyround_int((b[0] + b[2]) / 2.0), pyround_int((b[1] + b[3]) / 2.0)};
}

static std::vector<IRect> check_bbox_size(const IRect& b, const cv::Mat& noteheads, double unit) {
    long w = b[2] - b[0], h = b[3] - b[1];
    long cx = get_center(b).first;
    double nw = constants::NOTEHEAD_SIZE_RATIO * unit, nh = unit;
    std::vector<IRect> nb;
    if (std::abs(w - nw) > std::abs(w - nw * 2)) {
        IRect l{b[0], b[1], cx, b[3]}, r{cx, b[1], b[2], b[3]};
        l = adjust_bbox(l, noteheads);
        r = adjust_bbox(r, noteheads);
        auto a = check_bbox_size(l, noteheads, unit);
        nb.insert(nb.end(), a.begin(), a.end());
        auto c = check_bbox_size(r, noteheads, unit);
        nb.insert(nb.end(), c.begin(), c.end());
    }
    if (!nb.empty()) {
        std::vector<IRect> tmp;
        for (auto& x : nb) {
            auto s = check_bbox_size(x, noteheads, unit);
            tmp.insert(tmp.end(), s.begin(), s.end());
        }
        nb = tmp;
    } else {
        long num = pyround_int(h / nh);
        if (num > 0) {
            long sub = floordiv(h, num);
            for (long i = 0; i < num; ++i) nb.push_back(IRect{b[0], b[1] + i * sub, b[2], b[1] + (i + 1) * sub});
        }
    }
    return nb;
}

static std::vector<NoteheadWithStem> split_clumps(const NoteheadWithStem& n, const cv::Mat& noteheads,
                                                   const Staff& staff) {
    IRect b{(long)n.notehead.top_left.first, (long)n.notehead.top_left.second, (long)n.notehead.bottom_right.first,
            (long)n.notehead.bottom_right.second};
    auto boxes = check_bbox_size(b, noteheads, staff.average_unit_size);
    if (boxes.size() <= 1) return {n};
    std::vector<NoteheadWithStem> r;
    for (auto& x : boxes) {
        auto c = get_center(x);
        RRect rr{(double)c.first, (double)c.second, (double)(x[2] - x[0]), (double)(x[3] - x[1]), 0};
        r.push_back(NoteheadWithStem{make_ellipse(rr, n.notehead.contours, n.notehead.debug_id), n.stem, n.stem_direction});
    }
    return r;
}

std::vector<NoteheadWithStem> combine_noteheads_with_stems(std::vector<BoundingEllipse> noteheads,
                                                           const std::vector<RotatedBoundingBox>& stems) {
    std::vector<NoteheadWithStem> result;
    std::stable_sort(noteheads.begin(), noteheads.end(), [](auto& a, auto& b) { return a.box.cy < b.box.cy; });
    for (auto& nh : noteheads) {
        auto thick = nh.make_box_thicker(15);
        double tmajor = std::max(thick.box.w, thick.box.h);
        bool found = false;
        for (auto& stem : stems) {
            double d = std::hypot(stem.box.cx - thick.box.cx, stem.box.cy - thick.box.cy);
            if (!(d <= std::max(stem.box.w, stem.box.h) + tmajor + 1)) continue;
            if (stem.is_overlapping(thick)) {
                auto dir = stem.center.second < nh.center.second ? StemDirection::Up : StemDirection::Down;
                result.push_back(NoteheadWithStem{nh, stem, dir});
                found = true;
                break;
            }
        }
        if (!found) result.push_back(NoteheadWithStem{nh, std::nullopt, std::nullopt});
    }
    return result;
}

std::vector<std::shared_ptr<Note>> add_notes_to_staffs(const std::vector<StaffPtr>& staffs,
                                                       const std::vector<NoteheadWithStem>& noteheads,
                                                       const cv::Mat& pred) {
    std::vector<std::shared_ptr<Note>> result;
    for (auto& staff : staffs) {
        for (auto& chunk : noteheads) {
            if (!staff->is_on_staff_zone(chunk.notehead.center)) continue;
            auto center = chunk.notehead.center;
            auto point = staff->get_at(center.first);
            if (!point) continue;
            double u = point->average_unit_size;
            if (chunk.notehead.size.first < 0.5 * u || chunk.notehead.size.second < 0.5 * u) continue;
            for (auto& n : split_clumps(chunk, pred, *staff)) {
                point = staff->get_at(center.first);
                if (!point) continue;
                u = point->average_unit_size;
                auto& s = n.notehead.size;
                if (s.first < 0.5 * u || s.first > 3 * u || s.second < 0.5 * u || s.second > 2 * u) continue;
                int pos = point->find_position_in_unit_sizes(n.notehead.center);
                auto note = std::make_shared<Note>(n.notehead, pos, n.stem, n.stem_direction);
                result.push_back(note);
                staff->add_symbol(note);
            }
        }
    }
    return result;
}

}  // namespace homr
