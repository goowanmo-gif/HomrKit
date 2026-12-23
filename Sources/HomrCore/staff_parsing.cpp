// Port of homr/staff_parsing.py, homr/staff_dewarping.py and homr/staff_regions.py
#include <map>
#include <set>

#include <opencv2/imgproc.hpp>

#include "homr/model.hpp"
#include "homr/notes_bars.hpp"
#include "homr/tromr.hpp"

namespace homr {

std::vector<EncodedSymbol> restore_unmarked_triplets(const std::vector<EncodedSymbol>& symbols);

namespace {

// ---------- staff_dewarping.py ----------

using P2f = cv::Point2f;

bool is_degenerate(const P2f* t) {
    P2f v1 = t[1] - t[0], v2 = t[2] - t[0];
    double area = std::abs((double)v1.x * v2.y - (double)v1.y * v2.x) / 2.0;
    return area < 1e-6;
}

struct PiecewiseAffine {
    std::vector<P2f> src, dst;
    std::vector<std::array<int, 3>> simplices;
    std::vector<std::optional<cv::Mat>> mats;
    bool valid = false;

    void estimate(const std::vector<P2f>& s, const std::vector<P2f>& d) {
        src = s;
        dst = d;
        if (src.size() < 3) throw std::runtime_error("Need at least 3 points for triangulation");
        cv::Rect r = cv::boundingRect(src);
        cv::Subdiv2D subdiv(cv::Rect(r.x - 10, r.y - 10, r.width + 20, r.height + 20));
        for (auto& p : src) subdiv.insert(p);
        std::vector<cv::Vec6f> tris;
        subdiv.getTriangleList(tris);
        auto find = [&](float x, float y) -> int {
            int best = -1;
            double bd = 1e300;
            for (int i = 0; i < (int)src.size(); ++i) {
                double dd = std::hypot((double)src[i].x - x, (double)src[i].y - y);
                if (dd < bd) {
                    bd = dd;
                    best = i;
                }
            }
            return bd < 1e-3 ? best : -1;
        };
        for (auto& t : tris) {
            int a = find(t[0], t[1]), b = find(t[2], t[3]), c = find(t[4], t[5]);
            if (a >= 0 && b >= 0 && c >= 0) simplices.push_back({a, b, c});
        }
        for (auto& sx : simplices) {
            P2f st[3] = {src[sx[0]], src[sx[1]], src[sx[2]]};
            P2f dt[3] = {dst[sx[0]], dst[sx[1]], dst[sx[2]]};
            if (is_degenerate(st) || is_degenerate(dt)) {
                mats.push_back(std::nullopt);
                continue;
            }
            try {
                mats.push_back(cv::getAffineTransform(st, dt));
            } catch (...) {
                mats.push_back(std::nullopt);
            }
        }
        valid = true;
    }

    static bool in_tri_bary(double x, double y, const P2f* t) {
        double x0 = t[0].x, y0 = t[0].y, x1 = t[1].x, y1 = t[1].y, x2 = t[2].x, y2 = t[2].y;
        double den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
        if (std::abs(den) < 1e-10) return false;
        double a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / den;
        double b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / den;
        double c = 1 - a - b;
        return a >= -1e-10 && b >= -1e-10 && c >= -1e-10;
    }

    Point2 transform_point(Point2 p) const {
        if (!valid) return p;
        float px = (float)p.first, py = (float)p.second;
        int idx = -1;
        for (int j = 0; j < (int)simplices.size(); ++j) {
            P2f t[3] = {src[simplices[j][0]], src[simplices[j][1]], src[simplices[j][2]]};
            if (in_tri_bary(px, py, t)) {
                idx = j;
                break;
            }
        }
        if (idx < 0 || idx >= (int)mats.size() || !mats[idx]) return p;
        const cv::Mat& m = *mats[idx];
        // float32 matmul in numpy
        float x = (float)(m.at<double>(0, 0) * px + m.at<double>(0, 1) * py + m.at<double>(0, 2));
        float y = (float)(m.at<double>(1, 0) * px + m.at<double>(1, 1) * py + m.at<double>(1, 2));
        return {x, y};
    }

    Point2 inverse_transform_point(Point2 p) const {
        if (!valid) return p;
        for (size_t j = 0; j < simplices.size(); ++j) {
            if (!mats[j]) continue;
            P2f t[3] = {dst[simplices[j][0]], dst[simplices[j][1]], dst[simplices[j][2]]};
            auto cross = [&](const P2f& a, const P2f& b) {
                return (double)(b.x - a.x) * (p.second - a.y) - (double)(b.y - a.y) * (p.first - a.x);
            };
            double d1 = cross(t[0], t[1]), d2 = cross(t[1], t[2]), d3 = cross(t[2], t[0]);
            bool neg = d1 < 0 || d2 < 0 || d3 < 0, pos = d1 > 0 || d2 > 0 || d3 > 0;
            if (neg && pos) continue;
            cv::Mat inv;
            cv::invertAffineTransform(*mats[j], inv);
            double x = inv.at<double>(0, 0) * p.first + inv.at<double>(0, 1) * p.second + inv.at<double>(0, 2);
            double y = inv.at<double>(1, 0) * p.first + inv.at<double>(1, 1) * p.second + inv.at<double>(1, 2);
            return {x, y};
        }
        return p;
    }

    cv::Mat warp_image(const cv::Mat& image, int fill = 1) const {
        if (!valid) return image;
        cv::Mat out(image.size(), image.type(), cv::Scalar::all(fill));
        int H = image.rows, W = image.cols;
        for (size_t j = 0; j < simplices.size(); ++j) {
            if (!mats[j]) continue;
            P2f st[3] = {src[simplices[j][0]], src[simplices[j][1]], src[simplices[j][2]]};
            P2f dt[3] = {dst[simplices[j][0]], dst[simplices[j][1]], dst[simplices[j][2]]};
            if (is_degenerate(st) || is_degenerate(dt)) continue;
            cv::Rect sr = cv::boundingRect(std::vector<P2f>(st, st + 3));
            cv::Rect dr = cv::boundingRect(std::vector<P2f>(dt, dt + 3));
            if (sr.width <= 0 || sr.height <= 0 || dr.width <= 0 || dr.height <= 0) continue;
            P2f sc[3], dc[3];
            for (int k = 0; k < 3; ++k) {
                sc[k] = st[k] - P2f((float)sr.x, (float)sr.y);
                dc[k] = dt[k] - P2f((float)dr.x, (float)dr.y);
            }
            if (is_degenerate(sc) || is_degenerate(dc)) continue;
            cv::Mat wm;
            try {
                wm = cv::getAffineTransform(sc, dc);
            } catch (...) {
                continue;
            }
            cv::Mat src_crop = np_slice(image, sr.y, sr.y + sr.height, sr.x, sr.x + sr.width);
            if (src_crop.empty()) continue;
            cv::Mat dcrop;
            cv::warpAffine(src_crop, dcrop, wm, cv::Size(dr.width, dr.height), cv::INTER_LINEAR, cv::BORDER_CONSTANT,
                           cv::Scalar::all(fill));
            cv::Mat mask(dr.height, dr.width, CV_8U, cv::Scalar(0));
            std::vector<cv::Point> poly;
            for (int k = 0; k < 3; ++k) poly.emplace_back((int)dc[k].x, (int)dc[k].y);
            cv::fillConvexPoly(mask, poly, cv::Scalar(255));
            int y1 = dr.y, y2 = dr.y + dr.height, x1 = dr.x, x2 = dr.x + dr.width;
            int y1c = std::max(0, y1), y2c = std::min(H, y2), x1c = std::max(0, x1), x2c = std::min(W, x2);
            if (y2c <= y1c || x2c <= x1c) continue;
            for (int y = y1c; y < y2c; ++y)
                for (int x = x1c; x < x2c; ++x)
                    if (mask.at<uchar>(y - y1, x - x1) > 0) {
                        if (image.channels() == 1) out.at<uchar>(y, x) = dcrop.at<uchar>(y - y1, x - x1);
                        else out.at<cv::Vec3b>(y, x) = dcrop.at<cv::Vec3b>(y - y1, x - x1);
                    }
        }
        return out;
    }
};

struct StaffDewarping {
    std::shared_ptr<PiecewiseAffine> t;
    cv::Mat dewarp(const cv::Mat& img) const { return t ? t->warp_image(img, 1) : img; }
    Point2 dewarp_point(Point2 p) const { return t ? t->transform_point(p) : p; }
    Point2 undewarp_point(Point2 p) const { return t ? t->inverse_transform_point(p) : p; }
};

using Line = std::vector<std::pair<int, int>>;

StaffDewarping dewarp_staff_image(const cv::Mat& image, const Staff& staff, int index) {
    try {
        std::vector<Line> span, optimal;
        std::optional<double> first;
        int step = (int)(image.rows / 6.0);
        if (step != 0) {
            for (int y = 2; y < image.rows - 2; y += step) {
                Line pts;
                for (int x = 2; x < image.cols; x += 80) {
                    auto yv = staff.get_at(x);
                    if (!yv) continue;
                    double yo = yv->y[2];
                    int dy;
                    if (!first || *first == 0.0) {
                        first = yo;
                        dy = 0;
                    } else {
                        dy = (int)(yo - *first);
                    }
                    int px = x, py = y + dy;
                    const int margin = 10;
                    if (px < margin || px > image.cols - margin || py < margin || py > image.rows - margin) continue;
                    pts.emplace_back(px, py);
                }
                if (pts.size() > 2) {
                    double avg = 0;
                    for (auto& p : pts) avg += p.second;
                    avg /= pts.size();
                    span.push_back(pts);
                    Line o;
                    for (auto& p : pts) o.emplace_back(p.first, (int)avg);
                    optimal.push_back(o);
                }
            }
        }
        auto prep = [&](std::vector<Line> lines) {
            for (auto& l : lines) {
                l.insert(l.begin(), {0, l[0].second});
                l.push_back({image.cols, l.back().second});
            }
            lines.insert(lines.begin(), Line{{0, 0}, {image.cols, 0}});
            lines.push_back(Line{{0, image.rows}, {image.cols, image.rows}});
            std::vector<P2f> pts;
            for (auto& l : lines)
                for (auto& p : l) pts.emplace_back((float)p.first, (float)p.second);
            return pts;
        };
        auto t = std::make_shared<PiecewiseAffine>();
        t->estimate(prep(span), prep(optimal));
        return StaffDewarping{t};
    } catch (const std::exception& e) {
        log("Dewarping failed for staff " + std::to_string(index) + ": " + e.what());
        return StaffDewarping{nullptr};
    }
}

// ---------- staff_regions.py ----------

struct StaffRegions {
    std::vector<StaffPtr> staffs;
    static bool overlaps(const Staff& a, const Staff& b) { return !(b.min_x > a.max_x || a.min_x > b.max_x); }
    double above(const Staff& s) const {
        double r = 0;
        bool any = false;
        for (auto& o : staffs)
            if (o->min_y < s.min_y && overlaps(s, *o)) {
                r = any ? std::max(r, o->max_y) : o->max_y;
                any = true;
            }
        return any ? r : 0;
    }
    double below(const Staff& s) const {
        double r = 1e12;
        bool any = false;
        for (auto& o : staffs)
            if (o->max_y > s.max_y && overlaps(s, *o)) {
                r = any ? std::min(r, o->min_y) : o->min_y;
                any = true;
            }
        return any ? r : 1e12;
    }
};

// ---------- staff_parsing.py ----------

std::pair<int, int> canvas_size(int height, int width, int mt = 0, int mb = 0) {
    int hm = TROMR_MAX_HEIGHT - mt - mb;
    double ratio = (double)hm / TROMR_MAX_WIDTH;
    if ((double)height / width > ratio) return {(int)((double)width / height * hm), hm};
    return {TROMR_MAX_WIDTH, (int)((double)height / width * TROMR_MAX_WIDTH)};
}

int canvas_y_offset(int resized_h, int mt = 0, int mb = 0) {
    int hm = TROMR_MAX_HEIGHT - mt - mb;
    return (int)floordiv(hm - resized_h, 2) + mt;
}

cv::Mat center_on_canvas(const cv::Mat& image, std::pair<int, int> size) {
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(size.first, size.second));
    cv::Mat canvas(TROMR_MAX_HEIGHT, TROMR_MAX_WIDTH, image.channels() == 1 ? CV_8U : CV_8UC3, cv::Scalar::all(255));
    int yo = canvas_y_offset(resized.rows);
    cv::Mat dst = np_slice(canvas, yo, yo + resized.rows, 0, resized.cols);
    resized(cv::Rect(0, 0, dst.cols, dst.rows)).copyTo(dst);
    return canvas;
}

cv::Mat remove_black_contours_at_edges(cv::Mat gray, double unit) {
    cv::Mat thresh;
    cv::threshold(gray, thresh, 97, 255, cv::THRESH_BINARY);
    thresh = 255 - thresh;
    std::vector<std::vector<cv::Point>> contours;
    cv::Mat tc = thresh.clone();
    cv::findContours(tc, contours, cv::RETR_TREE, cv::CHAIN_APPROX_SIMPLE);
    double threshold = constants::black_spot_removal_threshold(unit);
    for (auto& c : contours) {
        cv::Rect r = cv::boundingRect(c);
        if (r.width < threshold || r.height < threshold) continue;
        bool edge = r.x == 0 || r.y == 0 || r.x + r.width == gray.cols || r.y + r.height == gray.rows;
        if (!edge) continue;
        if (cv::mean(thresh(r))[0] < 127) continue;
        gray(r).setTo(255);
    }
    return gray;
}

PointMapping undo_crop(double x, double y) {
    return [x, y](Point2 p) { return Point2{p.first + x, p.second + y}; };
}
PointMapping undo_resize(int h_before, int w_before, int h_after, int w_after) {
    double sx = (double)w_after / w_before, sy = (double)h_after / h_before;
    return [sx, sy](Point2 p) { return Point2{p.first / sx, p.second / sy}; };
}
PointMapping chain(std::vector<PointMapping> ms) {
    return [ms](Point2 p) {
        for (auto& m : ms) p = m(p);
        return p;
    };
}

struct Prepared {
    cv::Mat image;
    StaffPtr staff;
    PointMapping to_page;
};

Prepared prepare_staff_image(int index, const Staff& staff_in, const cv::Mat& page, const StaffRegions& regions) {
    double u = staff_in.average_unit_size;
    std::array<long, 4> region{(long)(staff_in.min_x - 2 * u), (long)std::max(staff_in.min_y - 4 * u, regions.above(staff_in)),
                               (long)(staff_in.max_x + 2 * u), (long)std::min(staff_in.max_y + 4 * u, regions.below(staff_in))};
    auto dims = canvas_size((int)(region[3] - region[1]), (int)(region[2] - region[0]));
    double scaling = (double)dims.second / (region[3] - region[1]);
    cv::Mat img;
    cv::resize(page, img, cv::Size((int)(page.cols * scaling), (int)(page.rows * scaling)));
    auto undo_scaling = undo_resize(page.rows, page.cols, img.rows, img.cols);
    std::array<double, 4> rg;
    for (int k = 0; k < 4; ++k) rg[k] = pyround(region[k] * scaling);
    cv::Point tl1;
    cv::Mat crop = crop_image_and_return_new_top(img, rg[0] - 10, rg[1] - 50, rg[2] + 10, rg[3] + 50, &tl1).clone();
    auto undo_crop1 = undo_crop(tl1.x, tl1.y);
    std::array<double, 4> rg2{rg[0] - tl1.x, rg[1] - tl1.y, rg[2] - tl1.x, rg[3] - tl1.y};
    double tlx = tl1.x / scaling, tly = tl1.y / scaling;
    auto staff = staff_in.transform_coordinates([&](Point2 p) {
        return Point2{(p.first - tlx) * scaling, (p.second - tly) * scaling};
    });
    log("Dewarping staff " + std::to_string(index));
    auto dewarp = dewarp_staff_image(crop, *staff, index);
    cv::Mat dewarped = dewarp.dewarp(crop);
    cv::Point tl2;
    cv::Mat cropped = crop_image_and_return_new_top(dewarped, rg2[0], rg2[1], rg2[2], rg2[3], &tl2).clone();
    auto undo_crop2 = undo_crop(tl2.x, tl2.y);
    cropped = remove_black_contours_at_edges(cropped, staff->average_unit_size);
    int bh = cropped.rows, bw = cropped.cols;
    cv::Mat canvas = center_on_canvas(cropped, dims);
    int ch = dims.second, cw = dims.first;
    int cyo = canvas_y_offset(ch);
    auto to_page = chain({undo_crop(0, -cyo), undo_resize(bh, bw, ch, cw), undo_crop2,
                          [dewarp](Point2 p) { return dewarp.undewarp_point(p); }, undo_crop1, undo_scaling});
    double sx = (double)cw / bw, sy = (double)ch / bh;
    double t2x = tl2.x, t2y = tl2.y;
    auto transformed = staff->transform_coordinates([&](Point2 p) {
        auto q = dewarp.dewarp_point(p);
        return Point2{(q.first - t2x) * sx, (q.second - t2y) * sy + cyo};
    });
    return Prepared{canvas, transformed, to_page};
}

std::vector<EncodedSymbol> parse_staff_image(int index, const Staff& staff, const cv::Mat& image,
                                             const StaffRegions& regions, const PointMapping& page_to_input) {
    auto prep = prepare_staff_image(index, staff, image, regions);
    log("Running TrOmr inference on staff image " + std::to_string(index));
    auto result = parse_staff_tromr(*prep.staff, prep.image);
    result = read_numbers(prep.image, result, *prep.staff);
    move_to_noteheads(result, *prep.staff);
    for (auto& s : result) {
        if (!s.coordinates || starts_with(s.rhythm, "chord")) continue;
        if (std::isnan(s.coordinates->first) || std::isnan(s.coordinates->second)) continue;
        s.image_coordinates = page_to_input(prep.to_page(*s.coordinates));
    }
    return result;
}

std::vector<bool> layout_of(const MultiStaff& row) {
    std::vector<bool> l;
    for (auto& s : row.staffs) l.push_back(s->is_grandstaff);
    return l;
}

std::optional<std::vector<int>> slots_in_layout(const std::vector<bool>& row, const std::vector<bool>& layout) {
    // combinations(range(len(layout)), len(row)) in lexicographic order
    int n = (int)layout.size(), k = (int)row.size();
    std::vector<std::vector<int>> matches;
    if (k > n) return std::nullopt;
    std::vector<int> c(k);
    std::iota(c.begin(), c.end(), 0);
    while (true) {
        bool ok = true;
        for (int i = 0; i < k; ++i)
            if (layout[c[i]] != row[i]) ok = false;
        if (ok) matches.push_back(c);
        int i = k - 1;
        while (i >= 0 && c[i] == n - k + i) --i;
        if (i < 0) break;
        c[i]++;
        for (int j = i + 1; j < k; ++j) c[j] = c[j - 1] + 1;
    }
    if (matches.size() == 1) return matches[0];
    return std::nullopt;
}

std::optional<std::vector<std::vector<int>>> assign_parts(const std::vector<MultiStaff>& staffs) {
    std::vector<std::vector<bool>> layouts;
    for (auto& r : staffs) {
        auto l = layout_of(r);
        if (std::find(layouts.begin(), layouts.end(), l) == layouts.end()) layouts.push_back(l);
    }
    // set iteration order is arbitrary in Python; max by len, first encountered
    std::vector<bool> largest = layouts[0];
    for (auto& l : layouts)
        if (l.size() > largest.size()) largest = l;
    for (auto& l : layouts)
        if (l.size() == largest.size() && l != largest) return std::nullopt;
    std::vector<std::vector<int>> result;
    for (auto& r : staffs) {
        auto s = slots_in_layout(layout_of(r), largest);
        if (!s) return std::nullopt;
        result.push_back(*s);
    }
    return result;
}

bool starts_any(const std::string& s, std::initializer_list<const char*> ps) {
    for (auto p : ps)
        if (starts_with(s, p)) return true;
    return false;
}

std::vector<EncodedSymbol> leading_signs(const std::vector<EncodedSymbol>& symbols,
                                         std::initializer_list<const char*> prefixes) {
    std::vector<EncodedSymbol> result;
    for (auto& s : symbols) {
        if (starts_any(s.rhythm, {"note", "rest", "measureRest"}) || contains(s.rhythm, "barline")) break;
        if (starts_any(s.rhythm, prefixes)) {
            if (!result.empty() && starts_any(result.back().rhythm, prefixes))
                if (starts_with(result.back().rhythm, "clef") || starts_with(s.rhythm, "clef"))
                    result.emplace_back("chord");
            result.push_back(s);
        }
    }
    return result;
}

std::vector<EncodedSymbol> measure_rests_like(const std::vector<EncodedSymbol>& symbols, bool is_grandstaff,
                                              const std::optional<std::vector<EncodedSymbol>>& clefs) {
    std::vector<std::string> positions = is_grandstaff ? std::vector<std::string>{"upper", "lower"}
                                                       : std::vector<std::string>{"upper"};
    std::vector<EncodedSymbol> result;
    if (clefs) result = *clefs;
    for (auto& s : leading_signs(symbols, {"keySignature", "timeSignature"}))
        if (s.rhythm != "chord") result.push_back(s);
    bool in_measure = false;
    for (auto& s : symbols) {
        if (starts_any(s.rhythm, {"note", "rest"}) && !in_measure) {
            for (size_t i = 0; i < positions.size(); ++i) {
                if (i > 0) result.emplace_back("chord");
                result.push_back(EncodedSymbol::with_position("measureRest", positions[i]));
            }
            in_measure = true;
        } else if (contains(s.rhythm, "barline") || contains(s.rhythm, "repeat")) {
            result.emplace_back(s.rhythm);
            in_measure = false;
        }
    }
    return result;
}

}  // namespace

std::vector<std::vector<EncodedSymbol>> parse_staffs(std::vector<MultiStaff> staffs, const cv::Mat& image,
                                                     const PointMapping& page_to_input) {
    std::vector<std::vector<int>> parts;
    for (auto& r : staffs) {
        std::vector<int> p(r.staffs.size());
        std::iota(p.begin(), p.end(), 0);
        parts.push_back(p);
    }
    std::set<size_t> sizes;
    for (auto& r : staffs) sizes.insert(r.staffs.size());
    if (sizes.size() > 1) {
        auto assigned = assign_parts(staffs);
        if (!assigned) {
            log("The layout changes on the page, reading every staff on its own");
            std::vector<MultiStaff> singles;
            for (auto& r : staffs)
                for (auto& s : r.break_apart()) singles.push_back(s);
            staffs = singles;
            parts.assign(staffs.size(), std::vector<int>{0});
        } else {
            parts = *assigned;
        }
    }
    size_t voices_n = 0;
    for (auto& r : staffs) voices_n = std::max(voices_n, r.staffs.size());
    std::vector<bool> layout;
    for (auto& r : staffs)
        if (r.staffs.size() == voices_n) {
            layout = layout_of(r);
            break;
        }
    StaffRegions regions;
    for (auto& r : staffs) regions.staffs.insert(regions.staffs.end(), r.staffs.begin(), r.staffs.end());
    std::map<std::pair<int, int>, std::vector<EncodedSymbol>> results;
    int i = 0;
    for (int voice = 0; voice < (int)voices_n; ++voice)
        for (int si = 0; si < (int)staffs.size(); ++si) {
            auto it = std::find(parts[si].begin(), parts[si].end(), voice);
            if (it == parts[si].end()) continue;
            auto& staff = staffs[si].staffs[it - parts[si].begin()];
            auto r = parse_staff_image(i, *staff, image, regions, page_to_input);
            i++;
            if (r.empty()) continue;
            results[{si, voice}] = r;
        }
    std::vector<std::vector<EncodedSymbol>> voices;
    for (int voice = 0; voice < (int)voices_n; ++voice) {
        std::vector<EncodedSymbol> rv;
        for (int si = 0; si < (int)parts.size(); ++si) {
            auto& slots = parts[si];
            std::optional<std::vector<EncodedSymbol>> symbols;
            if (results.count({si, voice})) symbols = results[{si, voice}];
            std::vector<const std::vector<EncodedSymbol>*> shown;
            for (int v : slots)
                if (results.count({si, v})) shown.push_back(&results[{si, v}]);
            bool in_slots = std::find(slots.begin(), slots.end(), voice) != slots.end();
            if (!in_slots && !shown.empty()) {
                std::optional<std::vector<EncodedSymbol>> clefs;
                for (auto& [key, val] : results)
                    if (key.second == voice) {
                        clefs = leading_signs(val, {"clef"});
                        break;
                    }
                symbols = measure_rests_like(*shown[0], layout[voice], clefs);
            }
            if (!symbols) continue;
            rv.insert(rv.end(), symbols->begin(), symbols->end());
            rv.emplace_back("newline");
        }
        voices.push_back(restore_unmarked_triplets(remove_duplicated_symbols(rv)));
    }
    return voices;
}

}  // namespace homr
