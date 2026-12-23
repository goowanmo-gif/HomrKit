// Port of homr/number_recognition.py: numerators of time signatures and multi-measure rests.
#include <map>
#include <regex>
#include <set>

#include <opencv2/imgproc.hpp>

#include "homr/model.hpp"
#include "homr/onnx.hpp"
#include "homr/vocabulary.hpp"

namespace homr {
namespace {

constexpr int CROP_PX = 8, CROP_HALF_WIDTH = 3, CROP_ABOVE = 5, CROP_BELOW = 1;
constexpr int CROP_WIDTH = 2 * CROP_HALF_WIDTH * CROP_PX;
constexpr int CROP_HEIGHT = (CROP_ABOVE + 4 + CROP_BELOW) * CROP_PX;
constexpr int DIGIT_CLASSES = 11;
const int DENOMINATORS[] = {0, 1, 2, 4, 8, 16, 32};
constexpr double min_probability = 0.6;

struct Lines {
    double top, unit;
};

std::optional<Lines> staff_lines(const Staff& staff, int height) {
    const int count = constants::number_of_lines_on_a_staff;
    std::map<int, int> counts;
    for (auto& p : staff.grid) counts[(int)p.y.size()]++;
    int length = 0, best = -1;
    for (auto& [l, c] : counts)
        if (c > best) {
            best = c;
            length = l;
        }
    std::vector<double> ys(length);
    for (int k = 0; k < length; ++k) {
        std::vector<double> v;
        for (auto& p : staff.grid)
            if ((int)p.y.size() == length) v.push_back(p.y[k]);
        ys[k] = median(v);
    }
    int best_g = 0;
    double best_d = 1e300;
    for (int i = 0; i < length; i += count) {
        double m = 0;
        for (int k = i; k < i + count; ++k) m += ys[k];
        m /= count;
        double d = std::abs(m - height / 2.0);
        if (d < best_d) {
            best_d = d;
            best_g = i;
        }
    }
    std::vector<double> diffs;
    for (int k = best_g + 1; k < best_g + count; ++k) diffs.push_back(ys[k] - ys[k - 1]);
    return Lines{ys[best_g], median(diffs)};
}

cv::Mat crop_at(const cv::Mat& gray, double x, const Lines& l) {
    double scale = CROP_PX / l.unit;
    cv::Mat m = (cv::Mat_<float>(2, 3) << (float)scale, 0.f, (float)(CROP_WIDTH / 2.0 - x * scale), 0.f, (float)scale,
                 (float)(CROP_ABOVE * CROP_PX - l.top * scale));
    cv::Mat out;
    cv::warpAffine(gray, out, m, cv::Size(CROP_WIDTH, CROP_HEIGHT), scale < 1 ? cv::INTER_AREA : cv::INTER_LINEAR,
                   cv::BORDER_CONSTANT, cv::Scalar(255));
    return out;
}

std::vector<float> softmax(const float* x, int n) {
    float mx = x[0];
    for (int i = 1; i < n; ++i) mx = std::max(mx, x[i]);
    std::vector<float> e(n);
    float s = 0;
    for (int i = 0; i < n; ++i) {
        e[i] = std::exp(x[i] - mx);
        s += e[i];
    }
    for (auto& v : e) v /= s;
    return e;
}

std::pair<std::optional<int>, double> decode_digits(const float* logits, int slots) {
    std::vector<int> classes;
    double prob = 1;
    for (int s = 0; s < slots; ++s) {
        auto p = softmax(logits + s * DIGIT_CLASSES, DIGIT_CLASSES);
        int c = (int)(std::max_element(p.begin(), p.end()) - p.begin());
        classes.push_back(c);
        prob *= p[c];
    }
    std::vector<int> digits;
    for (int c : classes)
        if (c > 0) digits.push_back(c - 1);
    int leading = (int)classes.size();
    if (!digits.empty())
        for (int k = 0; k < (int)classes.size(); ++k)
            if (classes[k] > 0) {
                leading = k;
                break;
            }
    if (digits.empty() || (int)digits.size() != (int)classes.size() - leading || digits[0] == 0)
        return {std::nullopt, prob};
    int v = 0;
    for (int d : digits) v = v * 10 + d;
    return {v, prob};
}

struct Reading {
    std::optional<int> numerator, denominator, count;
    double p_time, p_count;
};

std::vector<Reading> read(const std::vector<cv::Mat>& crops) {
    if (crops.empty()) return {};
    static std::unique_ptr<OnnxModel> model;
    if (!model) model = std::make_unique<OnnxModel>(model_path("numbers_v1.onnx"));
    std::vector<float> batch;
    for (auto& c : crops)
        for (int y = 0; y < c.rows; ++y)
            for (int x = 0; x < c.cols; ++x) batch.push_back(c.at<uchar>(y, x) / 255.0f);
    int n = (int)crops.size();
    auto res = model->run({{"crops", Tensor::floats({n, 1, CROP_HEIGHT, CROP_WIDTH}, batch)}});
    auto& num = res["numerator"].f;
    auto& den = res["denominator"].f;
    auto& cnt = res["count"].f;
    std::vector<Reading> out;
    for (int k = 0; k < n; ++k) {
        auto [nv, pn] = decode_digits(num.data() + k * 2 * DIGIT_CLASSES, 2);
        auto pd = softmax(den.data() + k * 7, 7);
        int di = (int)(std::max_element(pd.begin(), pd.end()) - pd.begin());
        std::optional<int> d = DENOMINATORS[di] ? std::optional<int>(DENOMINATORS[di]) : std::nullopt;
        auto [cv_, pc] = decode_digits(cnt.data() + k * 3 * DIGIT_CLASSES, 3);
        out.push_back(Reading{nv, d, cv_, pn * pd[di], pc});
    }
    return out;
}

bool is_barline(const EncodedSymbol& s) {
    static const std::regex r("^(barline|doublebarline|bolddoublebarline|repeatStart|repeatEnd|repeatEndStart)$");
    return std::regex_match(s.rhythm, r);
}
bool is_timed(const EncodedSymbol& s) {
    return (starts_with(s.rhythm, "note") || starts_with(s.rhythm, "rest")) && !contains(s.rhythm, "G");
}

std::vector<std::vector<int>> measures_of(const std::vector<EncodedSymbol>& symbols) {
    std::vector<std::vector<int>> ms(1);
    auto has_timed = [&](const std::vector<int>& m) {
        for (int j : m)
            if (is_timed(symbols[j])) return true;
        return false;
    };
    for (int i = 0; i < (int)symbols.size(); ++i) {
        if (is_barline(symbols[i])) {
            if (has_timed(ms.back())) ms.emplace_back();
        } else {
            ms.back().push_back(i);
        }
    }
    std::vector<std::vector<int>> r;
    for (auto& m : ms)
        if (has_timed(m)) r.push_back(m);
    return r;
}

std::optional<double> symbol_x(const EncodedSymbol& s) {
    if (!s.coordinates || std::isnan(s.coordinates->first)) return std::nullopt;
    return s.coordinates->first;
}

std::pair<double, double> staff_extent(const cv::Mat& gray, const Lines& l) {
    cv::Mat bin;
    cv::threshold(gray, bin, 0, 1, cv::THRESH_BINARY_INV | cv::THRESH_OTSU);
    cv::Mat has(1, gray.cols, CV_8U, cv::Scalar(0));
    std::vector<long> rows;
    for (int i = 0; i < 5; ++i) rows.push_back(pyround_int(l.top + i * l.unit));
    for (int x = 0; x < gray.cols; ++x) {
        int s = 0;
        for (long r : rows) {
            long rr = r < 0 ? r + gray.rows : r;  // numpy negative index
            if (rr >= 0 && rr < gray.rows) s += bin.at<uchar>((int)rr, x);
        }
        has.at<uchar>(0, x) = s >= 3;
    }
    int k = (int)std::max(1L, pyround_int(l.unit));
    cv::Mat closed;
    cv::morphologyEx(has, closed, cv::MORPH_CLOSE, cv::Mat::ones(1, k, CV_8U));
    int first = -1, last = -1;
    for (int x = 0; x < closed.cols; ++x)
        if (closed.at<uchar>(0, x)) {
            if (first < 0) first = x;
            last = x;
        }
    if (first < 0) return {0.0, (double)gray.cols};
    return {(double)first, (double)last};
}

bool is_multirest(const std::string& r) { return starts_with(r, "rest_") && !r.empty() && r.back() == 'm'; }

std::optional<int> full_measure_rest(const std::vector<EncodedSymbol>& symbols, const std::vector<int>& m,
                                     std::optional<Fraction> typical) {
    std::vector<int> timed;
    for (int i : m)
        if (is_timed(symbols[i])) timed.push_back(i);
    if (timed.empty()) return std::nullopt;
    for (int i : timed)
        if (!starts_with(symbols[i].rhythm, "rest")) return std::nullopt;
    for (int i : timed)
        if (is_multirest(symbols[i].rhythm)) return i;
    int longest = timed[0];
    for (int i : timed)
        if (symbols[i].get_duration().fraction > symbols[longest].get_duration().fraction) longest = i;
    auto d = symbols[longest].get_duration().fraction;
    if (d >= Fraction(1, 2) || (typical && d >= *typical)) return longest;
    return std::nullopt;
}

}  // namespace

std::vector<EncodedSymbol> read_numbers(const cv::Mat& gray_in, std::vector<EncodedSymbol> symbols, const Staff& staff) {
    cv::Mat gray = gray_in;
    if (gray.channels() == 3) cv::cvtColor(gray, gray, cv::COLOR_BGR2GRAY);
    auto lines_opt = staff_lines(staff, gray.rows);
    if (!lines_opt) return symbols;
    Lines lines = *lines_opt;
    std::vector<std::pair<int, double>> ts;
    for (int i = 0; i < (int)symbols.size(); ++i)
        if (starts_with(symbols[i].rhythm, "timeSignature/")) {
            auto x = symbol_x(symbols[i]);
            if (x) ts.emplace_back(i, *x);
        }
    std::vector<cv::Mat> crops;
    for (auto& [i, x] : ts) crops.push_back(crop_at(gray, x, lines));
    auto readings = read(crops);
    for (size_t k = 0; k < ts.size(); ++k) {
        auto& r = readings[k];
        bool den_ok = r.denominator && (*r.denominator == 2 || *r.denominator == 4 || *r.denominator == 8 ||
                                         *r.denominator == 16);
        if (r.numerator && *r.numerator != 0 && den_ok && r.p_time >= min_probability)
            symbols[ts[k].first].rhythm =
                "timeSignature" + std::to_string(*r.numerator) + "/" + std::to_string(*r.denominator);
    }
    if (staff.is_grandstaff) return symbols;
    auto measures = measures_of(symbols);
    std::vector<double> barlines;
    for (auto& s : staff.symbols)
        if (s->kind() == SymbolKind::BarLine) barlines.push_back(s->center.first);
    std::sort(barlines.begin(), barlines.end());
    auto extent = staff_extent(gray, lines);
    std::vector<double> bounds;
    for (double b : barlines)
        if (extent.first + 4 * lines.unit < b && b < extent.second - 2 * lines.unit) bounds.push_back(b);
    std::vector<double> starts{extent.first}, ends;
    starts.insert(starts.end(), bounds.begin(), bounds.end());
    ends = bounds;
    ends.push_back(extent.second);
    std::vector<std::pair<double, double>> intervals;
    for (size_t k = 0; k < starts.size(); ++k)
        if (ends[k] - starts[k] > 2 * lines.unit) intervals.emplace_back(starts[k], ends[k]);
    bool starts_with_bar = false;
    for (auto& s : symbols) {
        if (is_timed(s)) break;
        if (is_barline(s)) {
            starts_with_bar = true;
            break;
        }
    }
    if (starts_with_bar && !intervals.empty()) intervals.erase(intervals.begin());
    bool matches = intervals.size() == measures.size();
    std::vector<Fraction> lengths;
    for (auto& m : measures) {
        int nt = 0;
        Fraction len(0);
        for (int i : m)
            if (is_timed(symbols[i])) {
                nt++;
                len = len + symbols[i].get_duration().fraction;
            }
        if (nt > 1) lengths.push_back(len);
    }
    std::optional<Fraction> typical;
    if (!lengths.empty()) {
        auto s = lengths;
        std::stable_sort(s.begin(), s.end());
        typical = s[s.size() / 2];
    }
    struct RestInfo {
        int measure_no, rest;
        std::optional<std::pair<double, double>> bounds;
    };
    std::vector<RestInfo> rests;
    std::map<int, std::vector<int>> others;
    for (int mn = 0; mn < (int)measures.size(); ++mn) {
        auto& m = measures[mn];
        auto ri = full_measure_rest(symbols, m, typical);
        if (!ri) continue;
        std::optional<std::pair<double, double>> b;
        if (matches) b = intervals[mn];
        else if (auto x = symbol_x(symbols[*ri]))
            for (auto& iv : intervals)
                if (iv.first <= *x && *x <= iv.second) {
                    b = iv;
                    break;
                }
        if (b) {
            std::vector<double> xs;
            for (int i : m)
                if (starts_with(symbols[i].rhythm, "clef") || starts_with(symbols[i].rhythm, "keySignature") ||
                    starts_with(symbols[i].rhythm, "timeSignature"))
                    if (auto x = symbol_x(symbols[i]); x && *x > b->first) xs.push_back(*x);
            double start = xs.empty() ? b->first : *std::max_element(xs.begin(), xs.end()) + 1.5 * lines.unit;
            b = std::make_pair(start, b->second);
        }
        rests.push_back(RestInfo{mn, *ri, b});
        for (int i : m)
            if (i != *ri && (starts_with(symbols[i].rhythm, "rest") || starts_with(symbols[i].rhythm, "chord")))
                others[*ri].push_back(i);
    }
    std::vector<RestInfo> readable;
    for (auto& r : rests) {
        if (!r.bounds) continue;
        int same = 0;
        for (auto& o : rests)
            if (o.bounds == r.bounds) same++;
        if (matches || same == 1) readable.push_back(r);
    }
    std::vector<cv::Mat> rc;
    for (auto& r : readable) rc.push_back(crop_at(gray, (r.bounds->first + r.bounds->second) / 2, lines));
    auto rr = read(rc);
    std::map<int, std::optional<int>> numbers;
    for (size_t k = 0; k < readable.size(); ++k)
        if (rr[k].p_count >= min_probability) numbers[readable[k].rest] = rr[k].count;
    std::set<int> dropped;
    for (auto& r : rests) {
        std::optional<int> number;
        if (numbers.count(r.rest)) number = numbers[r.rest];
        if (!number || *number < 1) {
            if (is_multirest(symbols[r.rest].rhythm)) number = 1;
            else continue;
        }
        for (int i : others[r.rest]) dropped.insert(i);
        auto& s = symbols[r.rest];
        if (*number == 1) {
            s.rhythm = "measureRest";
            s.pitch = s.lift = s.articulation = s.slur = NONOTE;
        } else {
            s.rhythm = "rest_" + std::to_string(*number) + "m";
        }
    }
    std::vector<EncodedSymbol> out;
    for (int i = 0; i < (int)symbols.size(); ++i)
        if (!dropped.count(i)) out.push_back(symbols[i]);
    return out;
}

}  // namespace homr
