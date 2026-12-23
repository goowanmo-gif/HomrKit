// Port of homr/staff_detection.py and homr/find_peaks.py
#include "homr/staff_detection.hpp"

#include <map>
#include <set>

#include <opencv2/imgproc.hpp>

namespace homr {

using Frag = const RotatedBoundingBox*;

cv::Mat prepare_staff_image(const cv::Mat& img) {
    cv::Mat out, res;
    cv::erode(img, out, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 3)));
    cv::dilate(out, res, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(9, 3)));
    return res;
}

cv::Mat make_lines_stronger(const cv::Mat& img, cv::Size ks) {
    cv::Mat d, t;
    cv::dilate(img, d, cv::getStructuringElement(cv::MORPH_ELLIPSE, ks));
    cv::threshold(d, t, 0.1, 1, cv::THRESH_BINARY);
    return t;
}

namespace {

struct StaffLineSegment {
    int debug_id;
    std::vector<Frag> staff_fragments;
    double min_x, max_x, min_y, max_y;

    StaffLineSegment(int id, std::vector<Frag> frags) : debug_id(id), staff_fragments(std::move(frags)) {
        std::stable_sort(staff_fragments.begin(), staff_fragments.end(),
                         [](Frag a, Frag b) { return a->box.cx < b->box.cx; });
        min_x = min_y = 1e300;
        max_x = max_y = -1e300;
        for (auto l : staff_fragments) {
            min_x = std::min(min_x, l->center.first - l->size.first / 2);
            max_x = std::max(max_x, l->center.first + l->size.first / 2);
            min_y = std::min(min_y, l->center.second - l->size.second / 2);
            max_y = std::max(max_y, l->center.second + l->size.second / 2);
        }
    }

    StaffLineSegment merge(const StaffLineSegment& other) const {
        auto lines = staff_fragments;
        std::set<Frag> known(lines.begin(), lines.end());
        for (auto f : other.staff_fragments)
            if (known.insert(f).second) lines.push_back(f);
        return StaffLineSegment(debug_id, lines);
    }

    Frag get_at(double x) const {
        const double tol = constants::staff_line_segment_x_tolerance;
        for (auto f : staff_fragments)
            if (x >= f->center.first - f->size.first / 2 - tol && x <= f->center.first + f->size.first / 2 + tol)
                return f;
        return nullptr;
    }

    bool contains_all(const StaffLineSegment& req) const {
        std::set<Frag> mine(staff_fragments.begin(), staff_fragments.end());
        for (auto f : req.staff_fragments)
            if (!mine.count(f)) return false;
        return true;
    }
};

struct StaffAnchor {
    std::vector<StaffLineSegment> staff_lines;
    std::vector<double> unit_sizes;
    double average_unit_size;
    RotatedBoundingBox symbol;
    double max_y, min_y;
    int zone_start, zone_stop;

    StaffAnchor(std::vector<StaffLineSegment> lines, RotatedBoundingBox sym)
        : staff_lines(std::move(lines)), symbol(std::move(sym)) {
        std::vector<double> ys;
        for (auto& l : staff_lines) ys.push_back(l.staff_fragments[0]->get_center_extrapolated(symbol.center.first));
        std::sort(ys.begin(), ys.end());
        for (size_t i = 1; i < ys.size(); ++i) unit_sizes.push_back(std::abs(ys[i] - ys[i - 1]));
        average_unit_size = unit_sizes.empty() ? 0.0 : mean(unit_sizes);
        max_y = -1e300;
        min_y = 1e300;
        for (auto& l : staff_lines) {
            max_y = std::max(max_y, l.max_y);
            min_y = std::min(min_y, l.min_y);
        }
        const int ledger = 5;
        zone_start = (int)(min_y - ledger * average_unit_size);
        zone_stop = (int)(max_y + ledger * average_unit_size);
    }
};

using AnchorPtr = std::shared_ptr<StaffAnchor>;

struct RawStaff {
    RotatedBoundingBox bbox;
    int staff_id;
    std::vector<StaffLineSegment> lines;
    std::vector<AnchorPtr> anchors;
    double min_x, max_x, min_y, max_y;

    RawStaff(int id, std::vector<StaffLineSegment> l, std::vector<AnchorPtr> a)
        : staff_id(id), lines(std::move(l)), anchors(std::move(a)) {
        Contour all;
        for (auto& line : lines)
            for (auto f : line.staff_fragments) all.insert(all.end(), f->contours.begin(), f->contours.end());
        bbox = make_rotated(RRect::from(cv::minAreaRect(all)), all, id);
        min_x = bbox.center.first - bbox.size.first / 2;
        max_x = bbox.center.first + bbox.size.first / 2;
        min_y = bbox.center.second - bbox.size.second / 2;
        max_y = bbox.center.second + bbox.size.second / 2;
    }

    RawStaff merge(const RawStaff& other) const {
        std::vector<StaffLineSegment> l;
        for (size_t i = 0; i < lines.size(); ++i) l.push_back(other.lines[i].merge(lines[i]));
        auto a = anchors;
        a.insert(a.end(), other.anchors.begin(), other.anchors.end());
        return RawStaff(staff_id, l, a);
    }
};

struct StaffDraft {
    int staff_id;
    std::vector<StaffLineSegment> lines;
    std::vector<AnchorPtr> anchors;
    StaffDraft merge(const StaffDraft& other) const {
        std::vector<StaffLineSegment> l;
        for (size_t i = 0; i < lines.size(); ++i) l.push_back(other.lines[i].merge(lines[i]));
        auto a = anchors;
        a.insert(a.end(), other.anchors.begin(), other.anchors.end());
        return StaffDraft{staff_id, l, a};
    }
};

std::vector<StaffLineSegment> connect_staff_lines(const std::vector<Frag>& staff_lines, double unit_size) {
    std::vector<Frag> sorted = staff_lines;
    std::stable_sort(sorted.begin(), sorted.end(),
                     [](Frag a, Frag b) { return a->bottom_left.first > b->bottom_left.first; });
    std::vector<std::shared_ptr<std::vector<Frag>>> result, active;
    double last_cleanup = 0;
    while (!sorted.empty()) {
        Frag cur = sorted.back();
        sorted.pop_back();
        double x = cur->bottom_left.first;
        if (x - last_cleanup > constants::max_line_gap_size(unit_size)) {
            std::vector<std::shared_ptr<std::vector<Frag>>> keep;
            for (auto& item : active)
                if (x - item->back()->bottom_right.first < constants::max_line_gap_size(unit_size)) keep.push_back(item);
            active = keep;
            last_cleanup = x;
        }
        if (cur->box.w < constants::is_short_line(unit_size)) continue;
        bool connected = false;
        for (auto& line : active) {
            if (line->back()->is_overlapping_extrapolated(*cur, unit_size)) {
                line->push_back(cur);
                connected = true;
            }
        }
        if (!connected) {
            auto nl = std::make_shared<std::vector<Frag>>(std::vector<Frag>{cur});
            result.push_back(nl);
            active.push_back(nl);
        }
    }
    std::stable_sort(result.begin(), result.end(),
                     [](auto& a, auto& b) { return (*a)[0]->box.cy < (*b)[0]->box.cy; });
    std::vector<StaffLineSegment> out;
    for (size_t i = 0; i < result.size(); ++i) out.emplace_back((int)i, *result[i]);
    return out;
}

double extrapolated_line_y(const StaffLineSegment& line, double x) {
    Frag f = line.get_at(x);
    if (!f) f = line.staff_fragments[0];
    return f->get_center_extrapolated(x);
}

bool are_lines_crossing(const std::vector<StaffLineSegment>& lines) {
    for (size_t i = 0; i < lines.size(); ++i)
        for (size_t j = i + 1; j < lines.size(); ++j) {
            double s = std::max(lines[i].min_x, lines[j].min_x), e = std::min(lines[i].max_x, lines[j].max_x);
            if (s >= e) continue;
            double ds = extrapolated_line_y(lines[i], s) - extrapolated_line_y(lines[j], s);
            double de = extrapolated_line_y(lines[i], e) - extrapolated_line_y(lines[j], e);
            if (ds == 0 || de == 0 || (ds > 0) != (de > 0)) return true;
        }
    return false;
}

bool are_lines_parallel(const std::vector<StaffLineSegment>& lines, double unit_size) {
    std::vector<double> angles;
    std::vector<Frag> frags;
    for (auto& l : lines)
        for (auto f : l.staff_fragments) {
            angles.push_back(f->angle);
            frags.push_back(f);
        }
    if (angles.empty()) return false;
    double avg = mean(angles);
    for (auto f : frags)
        if (std::abs(f->angle - avg) > constants::max_angle_for_lines_to_be_parallel &&
            f->size.first > constants::is_short_connected_line(unit_size))
            return false;
    return true;
}

bool begins_or_ends_on_one_staff_line(const RotatedBoundingBox& line, const std::vector<StaffLineSegment>& staff_lines,
                                      double unit_size) {
    for (auto& sl : staff_lines) {
        Frag f = sl.get_at(line.center.first);
        if (!f) continue;
        double y = f->get_center_extrapolated(line.center.first);
        if (std::abs(y - line.center.second) < unit_size) return true;
    }
    return false;
}

std::vector<AnchorPtr> find_staff_anchors(const std::vector<RotatedBoundingBox>& staff_lines,
                                          const std::vector<RotatedBoundingBox>& anchor_symbols, bool are_clefs) {
    std::vector<AnchorPtr> result;
    for (auto& cs : anchor_symbols) {
        std::vector<RotatedBoundingBox> adjacent;
        if (are_clefs) {
            adjacent = {cs.move_to_x_horizontal_by(-10), cs, cs.move_to_x_horizontal_by(10),
                        cs.move_to_x_horizontal_by(30), cs.move_to_x_horizontal_by(60), cs.move_to_x_horizontal_by(80)};
        } else {
            adjacent = {cs.move_to_x_horizontal_by(-10), cs.move_to_x_horizontal_by(-5), cs,
                        cs.move_to_x_horizontal_by(5), cs.move_to_x_horizontal_by(10)};
        }
        for (auto& symbol : adjacent) {
            long est = pyround_int(symbol.size.second / (constants::number_of_lines_on_a_staff - 1));
            auto thick = symbol.make_box_taller((double)est);
            double tmajor = std::max(thick.box.w, thick.box.h);
            std::vector<Frag> overlapping;
            for (auto& sl : staff_lines) {
                double d = std::hypot(sl.box.cx - thick.box.cx, sl.box.cy - thick.box.cy);
                if (!(d <= std::max(sl.box.w, sl.box.h) + tmajor + 1)) continue;
                if (sl.is_intersecting(thick)) overlapping.push_back(&sl);
            }
            auto connected = connect_staff_lines(overlapping, (double)est);
            if ((int)connected.size() > constants::number_of_lines_on_a_staff) {
                std::vector<StaffLineSegment> f;
                for (auto& l : connected)
                    if ((l.max_x - l.min_x) > constants::is_short_connected_line((double)est)) f.push_back(l);
                connected = f;
            }
            if ((int)connected.size() != constants::number_of_lines_on_a_staff) continue;
            if (!are_lines_parallel(connected, (double)est)) continue;
            if (are_lines_crossing(connected)) continue;
            if (!are_clefs && !begins_or_ends_on_one_staff_line(symbol, connected, (double)est)) continue;
            result.push_back(std::make_shared<StaffAnchor>(connected, symbol));
        }
    }
    return result;
}

StaffDraft* get_staff_for_anchor(const StaffAnchor& anchor, std::vector<StaffDraft>& staffs) {
    for (auto& s : staffs)
        for (size_t i = 0; i < anchor.staff_lines.size(); ++i)
            if (s.lines[i].contains_all(anchor.staff_lines[i])) return &s;
    return nullptr;
}

std::vector<RawStaff> find_raw_staffs_by_connecting_line_fragments(const std::vector<AnchorPtr>& anchors,
                                                                   const std::vector<RotatedBoundingBox>& frags) {
    std::vector<StaffDraft> staffs;
    int staff_id = 0;
    for (auto& anchor : anchors) {
        StaffDraft* existing = get_staff_for_anchor(*anchor, staffs);
        std::vector<Frag> fs;
        for (auto& f : frags)
            if (f.center.second >= anchor->zone_start && f.center.second <= anchor->zone_stop) fs.push_back(&f);
        auto connected = connect_staff_lines(fs, anchor->average_unit_size);
        std::vector<StaffLineSegment> lines;
        for (auto& al : anchor->staff_lines) {
            std::vector<const StaffLineSegment*> matching;
            for (auto& l : connected)
                if (l.contains_all(al)) matching.push_back(&l);
            if (matching.size() == 1) lines.push_back(*matching[0]);
            else lines.push_back(al);
        }
        StaffDraft nd{staff_id, lines, {anchor}};
        if (existing) {
            StaffDraft merged = existing->merge(nd);
            staffs.erase(staffs.begin() + (existing - staffs.data()));
            staffs.push_back(merged);
        } else {
            staffs.push_back(nd);
        }
        staff_id++;
    }
    std::vector<RawStaff> out;
    for (auto& s : staffs) out.emplace_back(s.staff_id, s.lines, s.anchors);
    return out;
}

std::vector<RawStaff> remove_duplicate_staffs(const std::vector<RawStaff>& staffs) {
    std::vector<RawStaff> result;
    for (auto& s : staffs) {
        std::vector<size_t> overlapping;
        for (size_t i = 0; i < result.size(); ++i)
            if (s.bbox.is_overlapping(result[i].bbox)) overlapping.push_back(i);
        if (overlapping.empty()) {
            result.push_back(s);
            continue;
        }
        if (overlapping.size() >= 2) continue;
        if (result[overlapping[0]].anchors.size() < s.anchors.size()) {
            RRect key = result[overlapping[0]].bbox.box;
            std::vector<RawStaff> r;
            for (auto& x : result)
                if (!(x.bbox.box == key)) r.push_back(x);
            r.push_back(s);
            result = r;
        }
    }
    return result;
}

bool gap_has_ink(const RawStaff& l, const RawStaff& r, const cv::Mat& ink) {
    int x0 = std::max((int)l.max_x, 0), x1 = (int)r.min_x;
    int y0 = std::max((int)std::min(l.min_y, r.min_y), 0);
    int y1 = (int)std::max(l.max_y, r.max_y);
    if (x1 <= x0) return true;
    // numpy slicing clamps
    x1 = std::min(x1, ink.cols);
    y1 = std::min(y1, ink.rows);
    int ncols = x1 - x0;
    if (ncols <= 0) return false;  // mean of empty -> nan, nan >= 0.5 is False
    int with_ink = 0;
    for (int x = x0; x < x1; ++x) {
        bool any = false;
        for (int y = y0; y < y1 && !any; ++y) any = ink.at<uchar>(y, x) > 0;
        if (any) with_ink++;
    }
    return (double)with_ink / ncols >= 0.5;
}

bool continues(const RawStaff& l, const RawStaff& r) {
    std::vector<double> us;
    for (auto& a : l.anchors) us.push_back(a->average_unit_size);
    for (auto& a : r.anchors) us.push_back(a->average_unit_size);
    double unit = mean(us);
    double gap = r.min_x - l.max_x;
    if (unit <= 0 || gap < 0 || gap > 15 * unit) return false;
    int up = 0;
    for (size_t i = 0; i < l.lines.size(); ++i) {
        auto& ll = l.lines[i];
        auto& rl = r.lines[i];
        double ly = ll.staff_fragments.back()->get_center_extrapolated(ll.max_x);
        double ry = rl.staff_fragments.front()->get_center_extrapolated(rl.min_x);
        if (std::abs(ly - ry) <= unit / 2) up++;
    }
    return up >= constants::number_of_lines_on_a_staff - 1;
}

std::vector<RawStaff> merge_staffs_in_same_row(std::vector<RawStaff> result, const cv::Mat& ink) {
    std::stable_sort(result.begin(), result.end(), [](auto& a, auto& b) { return a.min_x < b.min_x; });
    size_t i = 0;
    while (i < result.size()) {
        long right = -1;
        for (size_t j = i + 1; j < result.size(); ++j)
            if (continues(result[i], result[j]) && gap_has_ink(result[i], result[j], ink)) {
                right = (long)j;
                break;
            }
        if (right < 0) {
            i++;
            continue;
        }
        RawStaff merged = result[i].merge(result[right]);
        // list.remove removes the first element equal (by box) to right
        RRect key = result[right].bbox.box;
        for (size_t k = 0; k < result.size(); ++k)
            if (result[k].bbox.box == key) {
                result.erase(result.begin() + k);
                break;
            }
        result[i] = merged;
    }
    return result;
}

std::vector<StaffPoint> resample_staff_segment(const StaffAnchor& anchor, const RawStaff& staff,
                                               const std::vector<int>& axis_range) {
    std::vector<StaffPoint> out;
    double x0 = anchor.symbol.center.first;
    std::vector<double> centers, angles;
    for (auto& l : anchor.staff_lines) {
        centers.push_back(l.staff_fragments[0]->get_center_extrapolated(x0));
        angles.push_back(l.staff_fragments[0]->angle);
    }
    StaffPoint previous(x0, centers, mean(angles));
    for (int x : axis_range) {
        std::vector<Frag> lines;
        for (auto& l : staff.lines) lines.push_back(l.get_at(x));
        std::vector<std::optional<double>> ac;
        std::vector<double> vals;
        for (auto f : lines) {
            if (f) {
                double c = f->get_center_extrapolated(x);
                ac.push_back(c);
                vals.push_back(c);
            } else {
                ac.push_back(std::nullopt);
            }
        }
        if (vals.empty()) continue;
        for (size_t i = 0; i + 1 < vals.size(); ++i) {
            if (vals[i + 1] - vals[i] < 0.5 * anchor.average_unit_size) {
                ac[i] = std::nullopt;
                ac[i + 1] = std::nullopt;
            }
        }
        for (size_t i = 0; i < previous.y.size() && i < ac.size(); ++i)
            if (ac[i] && std::abs(*ac[i] - previous.y[i]) > 0.5 * anchor.average_unit_size) ac[i] = std::nullopt;
        int prev = -1;
        int n = (int)ac.size();
        std::vector<int> order;
        for (int i = 0; i < n; ++i) order.push_back(i);
        for (int i = n - 1; i >= 0; --i) order.push_back(i);
        for (int i : order) {
            if (ac[i]) prev = i;
            else if (prev >= 0 && ac[prev]) ac[i] = *ac[prev] + anchor.average_unit_size * (i - prev);
        }
        bool incomplete = false;
        for (auto& c : ac)
            if (!c) incomplete = true;
        if (incomplete) continue;
        std::vector<double> la;
        for (auto f : lines)
            if (f) la.push_back(f->angle);
        std::vector<double> ys;
        for (auto& c : ac) ys.push_back(*c);
        previous = StaffPoint(x, ys, mean(la));
        out.push_back(previous);
    }
    return out;
}

static std::vector<int> py_range(long start, long stop, long step) {
    std::vector<int> r;
    for (long v = start; v < stop; v += step) r.push_back((int)v);
    return r;
}

StaffPtr resample_staff(const RawStaff& staff) {
    auto anchors = staff.anchors;
    std::stable_sort(anchors.begin(), anchors.end(),
                     [](auto& a, auto& b) { return a->symbol.center.first < b->symbol.center.first; });
    const int d = 10;
    auto rtd = [&](double x) -> long { return pyround_int(x / d) * d; };
    double start = floordivf(staff.min_x, d) * d;
    double stop = (floordivf(staff.max_x, d) + 1) * d;
    std::vector<StaffPoint> grid;
    double x = start;
    for (size_t i = 0; i < anchors.size(); ++i) {
        auto& a = anchors[i];
        auto to_left = py_range(rtd(x), rtd(a->symbol.center.first), d);
        std::vector<int> to_right;
        long right_stop;
        if (i + 1 < anchors.size()) {
            long s = (long)a->symbol.center.first;
            right_stop = (long)((a->symbol.center.first + anchors[i + 1]->symbol.center.first) / 2);
            to_right = py_range(s, right_stop, d);
        } else {
            right_stop = rtd(stop);
            to_right = py_range(rtd(a->symbol.center.first), right_stop, d);
        }
        x = (double)right_stop;
        std::reverse(to_left.begin(), to_left.end());
        auto left_pts = resample_staff_segment(*a, staff, to_left);
        std::reverse(left_pts.begin(), left_pts.end());
        grid.insert(grid.end(), left_pts.begin(), left_pts.end());
        auto right_pts = resample_staff_segment(*a, staff, to_right);
        grid.insert(grid.end(), right_pts.begin(), right_pts.end());
    }
    if (grid.empty()) throw std::runtime_error("Staff without grid points");
    return std::make_shared<Staff>(grid);
}

std::vector<StaffPtr> filter_edge_of_vision(const std::vector<StaffPtr>& staffs, int rows, int cols) {
    std::vector<double> widths;
    for (auto& s : staffs) widths.push_back(s->max_x - s->min_x);
    double usual = mean(widths);
    std::vector<StaffPtr> r;
    for (auto& s : staffs) {
        if (s->max_y >= rows || s->min_y < 0) continue;
        double w = s->max_x - s->min_x;
        bool shorter = w < usual / 2;
        bool bl = s->min_x < 0.01 * cols, br = s->max_x > 0.99 * cols;
        if ((bl || br) && shorter) continue;
        r.push_back(s);
    }
    return r;
}

std::pair<double, double> main_column(const std::vector<std::pair<double, double>>& ext) {
    double longest = -1e300;
    for (auto& [l, r] : ext) longest = std::max(longest, r - l);
    std::vector<double> ls, rs;
    for (auto& [l, r] : ext)
        if (r - l >= 0.75 * longest) {
            ls.push_back(l);
            rs.push_back(r);
        }
    return {median(ls), median(rs)};
}

double share_in_column(double l, double r, std::pair<double, double> c) {
    double inside = std::min(r, c.second) - std::max(l, c.first);
    return r > l ? inside / (r - l) : 0.0;
}

std::vector<StaffPtr> left_page(const std::vector<StaffPtr>& staffs) {
    std::vector<double> units;
    for (auto& s : staffs) units.push_back(s->average_unit_size);
    double unit = median(units);
    std::set<double> splits;
    for (auto& s : staffs) splits.insert(s->max_x);
    for (double split : splits) {
        std::vector<StaffPtr> l, r;
        for (auto& s : staffs) (s->max_x <= split ? l : r).push_back(s);
        if (l.size() < 2 || r.size() < 2) continue;
        double mn = 1e300;
        for (auto& s : r) mn = std::min(mn, s->min_x);
        if (mn - split < 2 * unit) continue;
        std::vector<double> lw, rw;
        for (auto& s : l) lw.push_back(s->max_x - s->min_x);
        for (auto& s : r) rw.push_back(s->max_x - s->min_x);
        if (median(lw) >= median(rw) / 2) return l;
    }
    return staffs;
}

std::vector<StaffPtr> filter_neighbor_page(std::vector<StaffPtr> staffs) {
    if (staffs.empty()) return staffs;
    staffs = left_page(staffs);
    std::vector<std::pair<double, double>> ext;
    for (auto& s : staffs) ext.emplace_back(s->min_x, s->max_x);
    auto col = main_column(ext);
    double min_w = (col.second - col.first) / 2;
    std::vector<StaffPtr> r;
    for (auto& s : staffs)
        if (s->max_x - s->min_x >= min_w || share_in_column(s->min_x, s->max_x, col) >= 0.5) r.push_back(s);
    return r;
}

std::vector<AnchorPtr> filter_unusual_anchors(const std::vector<AnchorPtr>& anchors) {
    if (anchors.empty()) return anchors;
    std::vector<double> u;
    for (auto& a : anchors) u.push_back(a->average_unit_size);
    double avg = mean(u);
    double var = 0;
    for (double v : u) var += (v - avg) * (v - avg);
    double sd = std::sqrt(var / u.size());
    std::vector<AnchorPtr> r;
    for (auto& a : anchors)
        if (!(std::abs(a->average_unit_size - avg) > 3 * sd)) r.push_back(a);
    return r;
}

std::vector<std::pair<int, int>> init_zone(const std::vector<AnchorPtr>& clef_anchors, int cols) {
    std::vector<std::pair<int, int>> ranges;
    for (auto& c : clef_anchors)
        ranges.emplace_back(std::max((int)c->symbol.bottom_left.first, 0),
                            std::min((int)(c->symbol.top_right.first + 10), cols));
    std::stable_sort(ranges.begin(), ranges.end(), [](auto& a, auto& b) { return a.first < b.first; });
    std::vector<std::pair<int, int>> result;
    for (size_t i = 0; i < ranges.size(); ++i) {
        if (i == 0) result.push_back(ranges[i]);
        else if (ranges[i].first < result.back().second) result.back() = {result.back().first, ranges[i].second};
        else result.push_back(ranges[i]);
    }
    return result;
}

std::vector<RotatedBoundingBox> find_five_line_groups(const cv::Mat& image, const std::vector<std::pair<int, int>>& zones,
                                                      double unit_size) {
    std::vector<RotatedBoundingBox> result;
    for (auto& z : zones) {
        int s = std::max(0, z.first), e = std::min(z.second, image.cols);
        cv::Mat slice = e > s ? image.colRange(s, e) : cv::Mat(image.rows, 0, image.type());
        auto groups = find_horizontal_lines(slice, unit_size);
        for (auto& g : groups) {
            int mn = *std::min_element(g.begin(), g.end()), mx = *std::max_element(g.begin(), g.end());
            double cy = (mn + mx) / 2.0;
            double cx = z.first + (z.second - z.first) / 2.0;
            int width = std::max(0, z.second - z.first);  // len(range)
            result.push_back(make_rotated(RRect{(double)(int)cx, (double)(int)cy, (double)width, (double)(int)(mx - mn), 0},
                                          Contour{}, 0));
        }
    }
    return result;
}

std::vector<RotatedBoundingBox> predict_other_anchors_from_clefs(const std::vector<AnchorPtr>& clef_anchors,
                                                                 const cv::Mat& image) {
    if (clef_anchors.empty()) return {};
    std::vector<double> u;
    std::vector<RotatedBoundingBox> syms;
    for (auto& a : clef_anchors) {
        u.push_back(a->average_unit_size);
        syms.push_back(a->symbol);
    }
    auto res = find_five_line_groups(image, init_zone(clef_anchors, image.cols), mean(u));
    std::vector<RotatedBoundingBox> out;
    for (auto& r : res)
        if (!r.is_overlapping_with_any(syms)) out.push_back(r);
    return out;
}

std::vector<RawStaff> find_staffs_without_clef(const std::vector<RawStaff>& raw_staffs,
                                               const std::vector<AnchorPtr>& clef_anchors,
                                               const std::vector<RotatedBoundingBox>& frags, const cv::Mat& image) {
    if (raw_staffs.empty() || clef_anchors.empty()) return {};
    std::vector<double> u;
    for (auto& a : clef_anchors) u.push_back(a->average_unit_size);
    double unit = mean(u);
    int width = image.cols;
    int sw = std::max(10, (int)(2 * unit));
    std::vector<std::pair<int, int>> zones;
    for (double f : {0.2, 0.35, 0.5, 0.65, 0.8}) zones.emplace_back((int)(f * width), std::min(width, (int)(f * width) + sw));
    std::vector<RotatedBoundingBox> staff_boxes;
    for (auto& s : raw_staffs) staff_boxes.push_back(s.bbox);
    std::vector<RotatedBoundingBox> boxes;
    for (auto& b : find_five_line_groups(image, zones, unit))
        if (!b.is_overlapping_with_any(staff_boxes)) boxes.push_back(b);
    auto anchors = filter_unusual_anchors(find_staff_anchors(frags, boxes, true));
    auto cands = remove_duplicate_staffs(find_raw_staffs_by_connecting_line_fragments(anchors, frags));
    std::vector<std::pair<double, double>> ext;
    for (auto& s : raw_staffs) ext.emplace_back(s.min_x, s.max_x);
    auto col = main_column(ext);
    double min_w = (col.second - col.first) / 2;
    std::vector<RawStaff> out;
    for (auto& c : cands) {
        if (!(c.max_x - c.min_x >= min_w)) continue;
        if (!(share_in_column(c.min_x, c.max_x, col) >= 0.9)) continue;
        bool ov = false;
        for (auto& s : raw_staffs)
            if (c.bbox.is_overlapping(s.bbox)) ov = true;
        if (!ov) out.push_back(c);
    }
    return out;
}

}  // namespace

std::vector<int> find_peaks(const std::vector<double>& v, std::optional<double> height, std::optional<double> distance,
                            std::optional<double> prominence) {
    int n = (int)v.size();
    if (n < 3) return {};
    std::vector<int> peaks;
    int i = 1;
    while (i < n - 1) {
        if (v[i] > v[i - 1]) {
            int j = i;
            while (j < n - 1 && v[j] == v[j + 1]) j++;
            if (j < n - 1 && v[j] > v[j + 1]) peaks.push_back((i + j) / 2);
            i = j + 1;
        } else if (v[i] == v[i - 1]) {
            int j = i;
            while (j < n - 1 && v[j] == v[j + 1]) j++;
            if (j < n - 1 && v[j] > v[j + 1]) peaks.push_back((i + j) / 2);
            i = j + 1;
        } else {
            i++;
        }
    }
    if (peaks.empty()) return {};
    if (height) {
        std::vector<int> p;
        for (int k : peaks)
            if (v[k] >= *height) p.push_back(k);
        peaks = p;
    }
    if (peaks.empty()) return {};
    if (prominence) {
        std::vector<int> p;
        for (int peak : peaks) {
            double lm = v[peak];
            for (int k = peak - 1; k >= 0; --k) {
                if (v[k] > v[peak]) break;
                lm = std::min(lm, v[k]);
            }
            double rm = v[peak];
            for (int k = peak + 1; k < n; ++k) {
                if (v[k] > v[peak]) break;
                rm = std::min(rm, v[k]);
            }
            if (v[peak] - std::max(lm, rm) >= *prominence) p.push_back(peak);
        }
        peaks = p;
    }
    if (peaks.empty()) return {};
    if (distance && peaks.size() > 1) {
        std::vector<int> idx(peaks.size());
        std::iota(idx.begin(), idx.end(), 0);
        std::stable_sort(idx.begin(), idx.end(), [&](int a, int b) { return v[peaks[a]] < v[peaks[b]]; });
        std::reverse(idx.begin(), idx.end());
        std::vector<int> keep;
        for (int k : idx) {
            int peak = peaks[k];
            bool ok = true;
            for (int q : keep)
                if (!(std::abs(q - peak) >= *distance)) {
                    ok = false;
                    break;
                }
            if (ok) keep.push_back(peak);
        }
        std::sort(keep.begin(), keep.end());
        peaks = keep;
    }
    return peaks;
}

std::vector<std::vector<int>> find_horizontal_lines(const cv::Mat& image, double unit_size, double line_threshold) {
    std::vector<double> count;
    count.push_back(0);
    for (int y = 0; y < image.rows; ++y) {
        int c = image.cols > 0 ? cv::countNonZero(image.row(y)) : 0;
        count.push_back((double)(uint16_t)c);
    }
    count.push_back(0);
    double m = mean(count);
    double var = 0;
    for (double c : count) var += (c - m) * (c - m);
    double sd = std::sqrt(var / count.size());
    if (sd == 0) return {};
    std::vector<double> norm;
    for (double c : count) norm.push_back((c - m) / sd);
    auto centers = find_peaks(norm, line_threshold, 0.7 * unit_size, 1.0);
    for (auto& c : centers) c -= 1;
    if ((int)centers.size() < constants::number_of_lines_on_a_staff) return {};
    // filter_line_peaks: only the groups are used
    std::vector<int> gaps;
    for (size_t k = 1; k < centers.size(); ++k) gaps.push_back(centers[k] - centers[k - 1]);
    std::sort(gaps.begin(), gaps.end());
    long cnt = std::max(5L, pyround_int(centers.size() * 0.2));
    std::vector<int> first(gaps.begin(), gaps.begin() + std::min<size_t>(cnt, gaps.size()));
    double approx_unit = mean(first);
    double max_gap = approx_unit * 1.5;
    std::vector<double> ext;
    ext.push_back(centers[0] - max_gap - 1);
    for (int c : centers) ext.push_back(c);
    std::vector<int> groups;
    int group = -1;
    for (size_t k = 1; k < ext.size(); ++k) {
        if (ext[k] - ext[k - 1] > max_gap) group++;
        groups.push_back(group);
    }
    std::map<int, std::vector<int>> grouped;
    for (size_t k = 0; k < centers.size(); ++k) grouped[groups[k]].push_back(centers[k]);
    std::vector<std::vector<int>> complete;
    for (auto& [g, cs] : grouped)
        if ((int)cs.size() == constants::number_of_lines_on_a_staff) {
            auto s = cs;
            std::sort(s.begin(), s.end());
            complete.push_back(s);
        }
    return complete;
}

std::vector<RotatedBoundingBox> break_wide_fragments(const std::vector<RotatedBoundingBox>& fragments, int limit) {
    std::vector<RotatedBoundingBox> result;
    for (auto& fragment : fragments) {
        RotatedBoundingBox rem = fragment;
        while (rem.size.first > limit) {
            int min_x = INT32_MAX;
            for (auto& c : rem.contours) min_x = std::min(min_x, c.x);
            Contour left, right;
            for (auto& c : rem.contours) (c.x < min_x + limit ? left : right).push_back(c);
            std::stable_sort(left.begin(), left.end(), [](auto& a, auto& b) { return a.x < b.x; });
            std::stable_sort(right.begin(), right.end(), [](auto& a, auto& b) { return a.x < b.x; });
            if (left.empty() || right.empty()) break;
            left.push_back(right[0]);
            right.push_back(left.back());
            result.push_back(create_rotated_bounding_box(left, rem.debug_id));
            rem = create_rotated_bounding_box(right, rem.debug_id);
        }
        result.push_back(rem);
    }
    return result;
}

std::optional<double> estimate_unit_size_from_clefs(const std::vector<RotatedBoundingBox>& frags,
                                                     const std::vector<RotatedBoundingBox>& clefs) {
    auto anchors = find_staff_anchors(frags, clefs, true);
    if (anchors.empty()) return std::nullopt;
    std::vector<double> u;
    for (auto& a : anchors) u.push_back(a->average_unit_size);
    return median(u);
}

std::vector<StaffPtr> detect_staff(const cv::Mat& image, const std::vector<RotatedBoundingBox>& frags,
                                   const std::vector<RotatedBoundingBox>& clefs_keys,
                                   const std::vector<RotatedBoundingBox>& bar_or_rests, const cv::Mat* symbols) {
    auto clef_anchors = find_staff_anchors(frags, clefs_keys, true);
    log("Found " + std::to_string(clef_anchors.size()) + " clefs");
    auto anchors = clef_anchors;
    auto others = predict_other_anchors_from_clefs(clef_anchors, image);
    log("Found " + std::to_string(others.size()) + " possible other clefs");
    auto a2 = find_staff_anchors(frags, others, true);
    anchors.insert(anchors.end(), a2.begin(), a2.end());
    auto a3 = find_staff_anchors(frags, bar_or_rests, false);
    anchors.insert(anchors.end(), a3.begin(), a3.end());
    anchors = filter_unusual_anchors(anchors);
    log("Found " + std::to_string(anchors.size()) + " staff anchors");
    auto raw_dup = find_raw_staffs_by_connecting_line_fragments(anchors, frags);
    log("Found " + std::to_string(raw_dup.size()) + " staffs");
    auto raw = remove_duplicate_staffs(raw_dup);
    cv::Mat ink;
    if (symbols) {
        ink = (image > 0) | (*symbols > 0);
    } else {
        ink = image;
    }
    raw = merge_staffs_in_same_row(raw, ink);
    auto without = find_staffs_without_clef(raw, clef_anchors, frags, image);
    raw.insert(raw.end(), without.begin(), without.end());
    std::vector<StaffPtr> staffs;
    for (auto& r : raw) staffs.push_back(resample_staff(r));
    staffs = filter_edge_of_vision(staffs, image.rows, image.cols);
    staffs = filter_neighbor_page(staffs);
    std::stable_sort(staffs.begin(), staffs.end(), [](auto& a, auto& b) { return a->min_y < b->min_y; });
    return staffs;
}

}  // namespace homr
