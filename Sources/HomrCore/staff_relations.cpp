// Port of homr/staff_relations.py
#include "homr/staff_relations.hpp"

#include <map>
#include <set>

#include <opencv2/imgproc.hpp>

#include "homr/onnx.hpp"

namespace homr {

namespace {
constexpr int SEPARATE = 0, GRAND_STAFF = 2, SAME_STAFF = 1;
constexpr double certain_probability = 0.9;
constexpr int pixels_per_unit = 4, margin_units = 10, start_units = 14;
constexpr int staff_rows = 16, outer_rows = 12, gap_rows = 40;
constexpr int crop_height = 2 * (outer_rows + staff_rows) + gap_rows;
constexpr int crop_width = (margin_units + start_units) * pixels_per_unit;
constexpr int channels = 5;
constexpr int end_units = 16;
constexpr int h_end_width = end_units * pixels_per_unit;
constexpr int h_gap_width = 64;
constexpr int h_crop_width = 2 * h_end_width + h_gap_width;
constexpr int h_crop_height = 2 * outer_rows + staff_rows;
const char* relations_model = "staff_relations_pdmx2-cc40992a36690003f7ed2bebe197016f19242fa6.onnx";
const char* pieces_model = "staff_pieces_h1-165e413e0edb2d8d2486e2bface8f345e6641ec9.onnx";

OnnxModel& model(const char* name) {
    static std::map<std::string, std::unique_ptr<OnnxModel>> cache;
    auto& m = cache[name];
    if (!m) m = std::make_unique<OnnxModel>(model_path(name));
    return *m;
}

double line_at(const Staff& s, int line, double x) {
    std::vector<double> xs, ys;
    for (auto& p : s.grid) {
        xs.push_back(p.x);
        ys.push_back(line >= 0 ? p.y[line] : p.y[p.y.size() + line]);
    }
    return np_interp(x, xs, ys);
}

struct Page {
    std::vector<cv::Mat> layers;  // CV_32F
    double scale;
};

Page page_channels(const InputPredictions& pred, double unit) {
    double scale = std::min(1.0, pixels_per_unit / unit);
    cv::Mat gray = pred.preprocessed;
    if (gray.channels() == 3) cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
    std::vector<cv::Mat> layers;
    layers.push_back(255 - gray);
    for (auto* m : {&pred.staff, &pred.symbols, &pred.stems_rest, &pred.clefs_keys}) {
        cv::Mat l;
        m->convertTo(l, CV_32S);
        l = l * 255;
        cv::Mat c;
        cv::min(cv::max(l, 0), 255, c);
        c.convertTo(c, CV_8U);
        layers.push_back(c);
    }
    cv::Size size(std::max(1L, pyround_int(gray.cols * scale)), std::max(1L, pyround_int(gray.rows * scale)));
    Page page;
    page.scale = scale;
    for (auto& l : layers) {
        cv::Mat r, f;
        cv::resize(l, r, size, 0, 0, cv::INTER_AREA);
        r.convertTo(f, CV_32F, 1.0 / 255);
        page.layers.push_back(f);
    }
    return page;
}

// Remaps every channel, returns (channels, rows, cols) flattened
void remap_into(const Page& page, const cv::Mat& map_x, const cv::Mat& map_y, std::vector<float>& out) {
    for (auto& layer : page.layers) {
        cv::Mat r;
        cv::remap(layer, r, map_x, map_y, cv::INTER_LINEAR, cv::BORDER_CONSTANT, 0);
        for (int y = 0; y < r.rows; ++y) {
            const float* p = r.ptr<float>(y);
            out.insert(out.end(), p, p + r.cols);
        }
    }
}

void fill_rows(cv::Mat& rows, const std::vector<int>& anchor_rows, const std::vector<std::vector<double>>& anchor_ys) {
    for (size_t i = 0; i + 1 < anchor_rows.size(); ++i) {
        int s = anchor_rows[i], e = anchor_rows[i + 1];
        for (int r = s; r < e; ++r) {
            double share = (double)(r - s) / (e - s);
            for (int c = 0; c < rows.cols; ++c)
                rows.at<double>(r, c) = anchor_ys[i][c] + share * (anchor_ys[i + 1][c] - anchor_ys[i][c]);
        }
    }
}

void crop_from_rows(const Page& page, const std::vector<double>& x, const cv::Mat& rows, std::vector<float>& out) {
    cv::Mat mx(rows.rows, rows.cols, CV_32F), my(rows.rows, rows.cols, CV_32F);
    for (int r = 0; r < rows.rows; ++r)
        for (int c = 0; c < rows.cols; ++c) {
            mx.at<float>(r, c) = (float)(x[c] * page.scale);
            my.at<float>(r, c) = (float)(rows.at<double>(r, c) * page.scale);
        }
    remap_into(page, mx, my, out);
}

void pair_crop(const Page& page, const Staff& upper, const Staff& lower, std::vector<float>& out) {
    double unit = (upper.average_unit_size + lower.average_unit_size) / 2;
    double left = std::min(upper.min_x, lower.min_x);
    std::vector<double> x(crop_width);
    for (int k = 0; k < crop_width; ++k) x[k] = left + ((double)k / pixels_per_unit - margin_units) * unit;
    std::vector<std::vector<double>> ys(6, std::vector<double>(crop_width));
    for (int k = 0; k < crop_width; ++k) {
        double ut = line_at(upper, 0, x[k]), ub = line_at(upper, -1, x[k]);
        double lt = line_at(lower, 0, x[k]), lb = line_at(lower, -1, x[k]);
        ys[0][k] = ut - 3 * unit;
        ys[1][k] = ut;
        ys[2][k] = ub;
        ys[3][k] = lt;
        ys[4][k] = lb;
        ys[5][k] = lb + 3 * unit;
    }
    std::vector<int> ar{0, 12, 28, 68, 84, 96};
    cv::Mat rows(crop_height, crop_width, CV_64F);
    fill_rows(rows, ar, ys);
    crop_from_rows(page, x, rows, out);
}

bool overlaps_horizontally(const Staff& u, const Staff& l) {
    double ov = std::min(u.max_x, l.max_x) - std::max(u.min_x, l.min_x);
    return ov > 0.3 * std::min(u.max_x - u.min_x, l.max_x - l.min_x);
}

std::vector<std::pair<int, int>> vertical_pairs(const std::vector<StaffPtr>& s) {
    std::vector<int> order(s.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return s[a]->min_y < s[b]->min_y; });
    std::vector<std::pair<int, int>> pairs;
    for (size_t p = 0; p < order.size(); ++p) {
        int i = order[p];
        int best = -1;
        for (size_t q = p + 1; q < order.size(); ++q) {
            int j = order[q];
            if (overlaps_horizontally(*s[i], *s[j]) && s[j]->min_y > s[i]->min_y) {
                if (best < 0 || s[j]->min_y < s[best]->min_y) best = j;
            }
        }
        if (best >= 0) pairs.emplace_back(i, best);
    }
    return pairs;
}

std::vector<std::vector<double>> softmax_rows(const std::vector<float>& logits, int n, int k) {
    std::vector<std::vector<double>> r(n, std::vector<double>(k));
    for (int a = 0; a < n; ++a) {
        float mx = -1e30f;
        for (int b = 0; b < k; ++b) mx = std::max(mx, logits[a * k + b]);
        float sum = 0;
        std::vector<float> e(k);
        for (int b = 0; b < k; ++b) {
            e[b] = std::exp(logits[a * k + b] - mx);
            sum += e[b];
        }
        for (int b = 0; b < k; ++b) r[a][b] = e[b] / sum;
    }
    return r;
}

double center_at(const Staff& s, double x) {
    std::vector<double> xs, ys;
    for (auto& p : s.grid) {
        xs.push_back(p.x);
        ys.push_back((p.y.front() + p.y.back()) / 2);
    }
    if ((xs.front() <= x && x <= xs.back()) || xs.size() < 2) return np_interp(x, xs, ys);
    double reach = 20 * s.average_unit_size;
    std::vector<double> nx, ny;
    for (size_t k = 0; k < xs.size(); ++k) {
        bool near = x > xs.back() ? xs[k] >= xs.back() - reach : xs[k] <= xs.front() + reach;
        if (near) {
            nx.push_back(xs[k]);
            ny.push_back(ys[k]);
        }
    }
    if (nx.size() < 2) {
        nx.clear();
        ny.clear();
        if (x > xs.back()) {
            nx = {xs[xs.size() - 2], xs.back()};
            ny = {ys[ys.size() - 2], ys.back()};
        } else {
            nx = {xs[0], xs[1]};
            ny = {ys[0], ys[1]};
        }
    }
    double mx = mean(nx), my = mean(ny), sxx = 0, sxy = 0;
    for (size_t k = 0; k < nx.size(); ++k) {
        sxx += (nx[k] - mx) * (nx[k] - mx);
        sxy += (nx[k] - mx) * (ny[k] - my);
    }
    double slope = sxx == 0 ? 0 : sxy / sxx;
    double intercept = my - slope * mx;
    return slope * x + intercept;
}

double offset(const Staff& l, const Staff& r) {
    double m = (l.max_x + r.min_x) / 2;
    return center_at(r, m) - center_at(l, m);
}

bool is_same_row(const Staff& l, const Staff& r) {
    if (r.min_x <= l.min_x || r.max_x <= l.max_x) return false;
    double unit = (l.average_unit_size + r.average_unit_size) / 2;
    return std::abs(offset(l, r)) < 4 * unit;
}

std::vector<std::pair<int, int>> horizontal_pairs(const std::vector<StaffPtr>& s) {
    std::vector<std::pair<int, int>> pairs;
    for (size_t i = 0; i < s.size(); ++i) {
        int best = -1;
        for (size_t j = 0; j < s.size(); ++j) {
            if (j == i || !is_same_row(*s[i], *s[j])) continue;
            if (best < 0 || s[j]->min_x < s[best]->min_x) best = (int)j;
        }
        if (best >= 0) pairs.emplace_back((int)i, best);
    }
    return pairs;
}

std::vector<double> linspace(double a, double b, int n) {
    std::vector<double> r(n);
    if (n == 1) {
        r[0] = a;
        return r;
    }
    double step = (b - a) / (n - 1);
    for (int k = 0; k < n; ++k) r[k] = a + k * step;
    r[n - 1] = b;
    return r;
}

void horizontal_crop(const Page& page, const Staff& l, const Staff& r, std::vector<float>& out) {
    double unit = (l.average_unit_size + r.average_unit_size) / 2;
    std::vector<double> x, blend;
    for (int k = 0; k < h_end_width; ++k) {
        double share = (double)k / h_end_width;
        x.push_back(l.max_x + (share - 1) * end_units * unit);
        blend.push_back(0);
    }
    auto gap = linspace(l.max_x, r.min_x, h_gap_width);
    auto gb = linspace(0, 1, h_gap_width);
    x.insert(x.end(), gap.begin(), gap.end());
    blend.insert(blend.end(), gb.begin(), gb.end());
    for (int k = 0; k < h_end_width; ++k) {
        double share = (double)k / h_end_width;
        x.push_back(r.min_x + share * end_units * unit);
        blend.push_back(1);
    }
    int n = (int)x.size();
    std::vector<std::vector<double>> ys(4, std::vector<double>(n));
    for (int k = 0; k < n; ++k) {
        double t = (1 - blend[k]) * line_at(l, 0, x[k]) + blend[k] * line_at(r, 0, x[k]);
        double b = (1 - blend[k]) * line_at(l, -1, x[k]) + blend[k] * line_at(r, -1, x[k]);
        ys[0][k] = t - 3 * unit;
        ys[1][k] = t;
        ys[2][k] = b;
        ys[3][k] = b + 3 * unit;
    }
    cv::Mat rows(h_crop_height, n, CV_64F);
    fill_rows(rows, {0, 12, 28, 40}, ys);
    crop_from_rows(page, x, rows, out);
}

StaffPtr join_pieces(const Staff& l, const Staff& r) {
    auto grid = l.grid;
    for (auto& p : r.grid)
        if (p.x > l.max_x) grid.push_back(p);
    auto j = std::make_shared<Staff>(grid);
    j->symbols = l.symbols;
    j->symbols.insert(j->symbols.end(), r.symbols.begin(), r.symbols.end());
    return j;
}

StaffPtr merge_grand_staff(const StaffPtr& upper, const StaffPtr& lower) {
    std::set<long> a, b;
    for (auto& p : upper->grid) a.insert(pyround_int(p.x));
    for (auto& p : lower->grid) b.insert(pyround_int(p.x));
    int common = 0;
    for (long v : a)
        if (b.count(v)) common++;
    if (common >= 2) return upper->merge(*lower);
    std::vector<StaffPoint> points;
    for (auto& p : upper->grid)
        if (lower->min_x <= p.x && p.x <= lower->max_x) points.push_back(p);
    if (points.empty()) return upper;
    std::vector<StaffPoint> rs;
    int nl = (int)lower->grid[0].y.size();
    for (auto& p : points) {
        std::vector<double> ys;
        for (int line = 0; line < nl; ++line) ys.push_back(line_at(*lower, line, p.x));
        rs.emplace_back(p.x, ys, p.angle);
    }
    Staff resampled(rs);
    resampled.symbols = lower->symbols;
    Staff cut(points);
    cut.symbols = upper->symbols;
    return cut.merge(resampled);
}

}  // namespace

double np_interp(double x, const std::vector<double>& xs, const std::vector<double>& ys) {
    size_t n = xs.size();
    if (n == 0) return std::nan("");
    if (x <= xs[0]) return ys[0];
    if (x >= xs[n - 1]) return ys[n - 1];
    size_t j = std::upper_bound(xs.begin(), xs.end(), x) - xs.begin();  // xs[j-1] <= x < xs[j]
    double x0 = xs[j - 1], x1 = xs[j];
    if (x1 == x0) return ys[j - 1];
    double slope = (ys[j] - ys[j - 1]) / (x1 - x0);
    return slope * (x - x0) + ys[j - 1];
}

std::vector<StaffPtr> join_pieces_with_model(const InputPredictions& pred, const std::vector<StaffPtr>& staffs) {
    auto pairs = horizontal_pairs(staffs);
    if (pairs.empty()) return staffs;
    std::vector<double> u;
    for (auto& s : staffs) u.push_back(s->average_unit_size);
    auto page = page_channels(pred, median(u));
    std::vector<float> crops, feats;
    for (auto& [i, j] : pairs) {
        horizontal_crop(page, *staffs[i], *staffs[j], crops);
        auto& l = *staffs[i];
        auto& r = *staffs[j];
        double unit = (l.average_unit_size + r.average_unit_size) / 2;
        feats.push_back((float)(offset(l, r) / unit));
        feats.push_back((float)((r.min_x - l.max_x) / unit / 10));
        feats.push_back((float)std::log(l.average_unit_size / r.average_unit_size));
        feats.push_back((float)((l.max_x - l.min_x) / unit / 100));
        feats.push_back((float)((r.max_x - r.min_x) / unit / 100));
    }
    int n = (int)pairs.size();
    auto res = model(pieces_model).run({{"crop", Tensor::floats({n, channels, h_crop_height, h_crop_width}, crops)},
                                        {"features", Tensor::floats({n, 5}, feats)}});
    auto prob = softmax_rows(res.begin()->second.f, n, 2);
    std::map<int, int> right_of;
    for (int k = 0; k < n; ++k)
        if (prob[k][SAME_STAFF] > 0.5) right_of[pairs[k].first] = pairs[k].second;
    std::vector<int> order(staffs.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return staffs[a]->min_x < staffs[b]->min_x; });
    std::set<int> used;
    std::vector<StaffPtr> result;
    for (int i : order) {
        if (used.count(i)) continue;
        used.insert(i);
        StaffPtr staff = staffs[i];
        int j = i;
        while (right_of.count(j) && !used.count(right_of[j])) {
            j = right_of[j];
            used.insert(j);
            staff = join_pieces(*staff, *staffs[j]);
        }
        result.push_back(staff);
    }
    std::stable_sort(result.begin(), result.end(), [](auto& a, auto& b) { return a->min_y < b->min_y; });
    return result;
}

std::vector<MultiStaff> group_staffs_with_model(const InputPredictions& pred, const std::vector<StaffPtr>& staffs) {
    auto pairs = vertical_pairs(staffs);
    std::vector<std::vector<double>> prob;
    if (!pairs.empty()) {
        std::vector<double> u;
        for (auto& s : staffs) u.push_back(s->average_unit_size);
        auto page = page_channels(pred, median(u));
        std::vector<float> crops;
        for (auto& [i, j] : pairs) pair_crop(page, *staffs[i], *staffs[j], crops);
        int n = (int)pairs.size();
        auto res = model(relations_model).run({{"crop", Tensor::floats({n, channels, crop_height, crop_width}, crops)}});
        prob = softmax_rows(res.begin()->second.f, n, 3);
        for (int k = 0; k < n; ++k) {
            const char* names[] = {"separate", "same system", "grand staff"};
            int best = (int)(std::max_element(prob[k].begin(), prob[k].end()) - prob[k].begin());
            log("Staffs " + std::to_string(pairs[k].first) + " and " + std::to_string(pairs[k].second) + ": " + names[best]);
        }
    }
    std::vector<int> system_of(staffs.size());
    std::iota(system_of.begin(), system_of.end(), 0);
    auto find = [&](int i) {
        while (system_of[i] != i) i = system_of[i];
        return i;
    };
    for (size_t k = 0; k < pairs.size(); ++k)
        if (prob[k][SEPARATE] < 0.5) system_of[find(pairs[k].second)] = find(pairs[k].first);
    // _select_grand_staffs
    std::vector<int> cands;
    for (size_t k = 0; k < prob.size(); ++k) {
        double mx = *std::max_element(prob[k].begin(), prob[k].end());
        if (prob[k][GRAND_STAFF] == mx && prob[k][SEPARATE] < 0.5) cands.push_back((int)k);
    }
    std::stable_sort(cands.begin(), cands.end(), [&](int a, int b) { return -prob[a][GRAND_STAFF] < -prob[b][GRAND_STAFF]; });
    std::set<int> used;
    std::map<int, int> grand;
    for (int k : cands) {
        if (used.count(pairs[k].first) || used.count(pairs[k].second)) continue;
        used.insert(pairs[k].first);
        used.insert(pairs[k].second);
        grand[pairs[k].first] = pairs[k].second;
    }
    std::set<int> lower;
    for (auto& [a, b] : grand) lower.insert(b);
    std::vector<int> root_order;
    std::map<int, std::vector<StaffPtr>> systems;
    for (int i = 0; i < (int)staffs.size(); ++i) {
        if (lower.count(i)) continue;
        StaffPtr s = staffs[i];
        if (grand.count(i)) s = merge_grand_staff(s, staffs[grand[i]]);
        int r = find(i);
        if (!systems.count(r)) root_order.push_back(r);
        systems[r].push_back(s);
    }
    std::set<int> uncertain;
    for (size_t k = 0; k < pairs.size(); ++k)
        if (find(pairs[k].first) == find(pairs[k].second) && prob[k][SEPARATE] > 1 - certain_probability)
            uncertain.insert(find(pairs[k].first));
    std::vector<MultiStaff> result;
    for (int r : root_order) {
        auto& sys = systems[r];
        result.emplace_back(sys, std::vector<RotatedBoundingBox>{}, sys.size() > 1 && !uncertain.count(r));
    }
    std::stable_sort(result.begin(), result.end(), [](auto& a, auto& b) { return a.staffs[0]->min_y < b.staffs[0]->min_y; });
    return result;
}

}  // namespace homr
