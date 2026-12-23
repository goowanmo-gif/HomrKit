// homr C++ port: preprocessing, segmentation and the page pipeline.
// Port of homr/main.py, autocrop.py, resize.py, color_adjust.py, noise_filtering.py and
// segmentation/inference_segnet.py. Based on homr (https://github.com/liebharc/homr),
// licensed under AGPL-3.0 with the homr app permission (see LICENSE and LICENSE_EXCEPTION.md).
#include "homr/homr.hpp"

#include <chrono>
#include <cstdint>
#include <opencv2/imgproc.hpp>

#include "homr/bounding_boxes.hpp"
#include "homr/common.hpp"
#include "homr/model.hpp"
#include "homr/notes_bars.hpp"
#include "homr/onnx.hpp"
#include "homr/staff_detection.hpp"
#include "homr/staff_relations.hpp"
#include "homr/system_repair.hpp"
#include "homr/tromr.hpp"

namespace homr {

std::vector<std::vector<EncodedSymbol>> parse_staffs(std::vector<MultiStaff> staffs, const cv::Mat& image,
                                                     const PointMapping& page_to_input);

namespace {

double seconds_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

// ---------------------------------------------------------------- resize (Pillow BICUBIC)

constexpr int PRECISION_BITS = 32 - 8 - 2;

double bicubic_filter(double x) {
    const double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

struct Coeffs {
    int ksize;
    std::vector<int> bounds;  // xmin, xmax per output pixel
    std::vector<int> kk;      // fixed point weights
};

Coeffs precompute_coeffs(int in_size, int out_size) {
    const double support_base = 2.0;
    double scale = static_cast<double>(in_size) / out_size;
    double filterscale = scale < 1.0 ? 1.0 : scale;
    double support = support_base * filterscale;
    int ksize = static_cast<int>(std::ceil(support)) * 2 + 1;
    Coeffs c;
    c.ksize = ksize;
    c.bounds.resize(out_size * 2);
    c.kk.assign(static_cast<size_t>(out_size) * ksize, 0);
    std::vector<double> k(ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        double center = (xx + 0.5) * scale;
        double ww = 0.0;
        double ss = 1.0 / filterscale;
        int xmin = static_cast<int>(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = static_cast<int>(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        for (int x = 0; x < xmax; ++x) {
            double w = bicubic_filter((x + xmin - center + 0.5) * ss);
            k[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; ++x) {
            double v = ww != 0.0 ? k[x] / ww : k[x];
            c.kk[static_cast<size_t>(xx) * ksize + x] =
                v < 0 ? static_cast<int>(-0.5 + v * (1U << PRECISION_BITS))
                      : static_cast<int>(0.5 + v * (1U << PRECISION_BITS));
        }
        c.bounds[xx * 2] = xmin;
        c.bounds[xx * 2 + 1] = xmax;
    }
    return c;
}

inline uint8_t clip8(int64_t in) {
    int64_t v = in >> PRECISION_BITS;
    if (v < 0) return 0;
    if (v > 255) return 255;
    return static_cast<uint8_t>(v);
}

cv::Mat resample_horizontal(const cv::Mat& in, int out_w) {
    Coeffs c = precompute_coeffs(in.cols, out_w);
    int ch = in.channels();
    cv::Mat out(in.rows, out_w, in.type());
    for (int y = 0; y < in.rows; ++y) {
        const uint8_t* src = in.ptr<uint8_t>(y);
        uint8_t* dst = out.ptr<uint8_t>(y);
        for (int xx = 0; xx < out_w; ++xx) {
            int xmin = c.bounds[xx * 2], xmax = c.bounds[xx * 2 + 1];
            const int* k = &c.kk[static_cast<size_t>(xx) * c.ksize];
            for (int b = 0; b < ch; ++b) {
                int64_t ss = int64_t(1) << (PRECISION_BITS - 1);
                for (int x = 0; x < xmax; ++x) ss += int64_t(src[(x + xmin) * ch + b]) * k[x];
                dst[xx * ch + b] = clip8(ss);
            }
        }
    }
    return out;
}

cv::Mat resample_vertical(const cv::Mat& in, int out_h) {
    Coeffs c = precompute_coeffs(in.rows, out_h);
    int ch = in.channels();
    int row = in.cols * ch;
    cv::Mat out(out_h, in.cols, in.type());
    for (int yy = 0; yy < out_h; ++yy) {
        int ymin = c.bounds[yy * 2], ymax = c.bounds[yy * 2 + 1];
        const int* k = &c.kk[static_cast<size_t>(yy) * c.ksize];
        uint8_t* dst = out.ptr<uint8_t>(yy);
        for (int i = 0; i < row; ++i) {
            int64_t ss = int64_t(1) << (PRECISION_BITS - 1);
            for (int y = 0; y < ymax; ++y) ss += int64_t(in.ptr<uint8_t>(y + ymin)[i]) * k[y];
            dst[i] = clip8(ss);
        }
    }
    return out;
}

// ---------------------------------------------------------------- autocrop

constexpr double max_chromaticity_difference = 0.07;

// Median chromaticity of pixels (N x 3, uint8)
cv::Vec3d median_chromaticity(const std::vector<cv::Vec3b>& pixels) {
    std::vector<float> c[3];
    for (auto& p : pixels) {
        float v0 = p[0] + 1.0f, v1 = p[1] + 1.0f, v2 = p[2] + 1.0f;
        float s = v0 + v1 + v2;
        c[0].push_back(v0 / s);
        c[1].push_back(v1 / s);
        c[2].push_back(v2 / s);
    }
    return {median(c[0]), median(c[1]), median(c[2])};
}

std::vector<cv::Vec3b> pixels_of(const cv::Mat& img) {
    std::vector<cv::Vec3b> out;
    out.reserve(static_cast<size_t>(img.rows) * img.cols);
    for (int y = 0; y < img.rows; ++y)
        for (int x = 0; x < img.cols; ++x) out.push_back(img.at<cv::Vec3b>(y, x));
    return out;
}

bool is_paper(const cv::Mat& img, const cv::Vec3d& paper) {
    if (img.empty()) return true;
    auto c = median_chromaticity(pixels_of(img));
    double d = std::abs(c[0] - paper[0]) + std::abs(c[1] - paper[1]) + std::abs(c[2] - paper[2]);
    return d <= max_chromaticity_difference;
}

cv::Mat region(const cv::Mat& img, int x0, int y0, int x1, int y1) {
    x0 = std::clamp(x0, 0, img.cols);
    x1 = std::clamp(x1, 0, img.cols);
    y0 = std::clamp(y0, 0, img.rows);
    y1 = std::clamp(y1, 0, img.rows);
    if (x1 <= x0 || y1 <= y0) return cv::Mat();
    return img(cv::Rect(x0, y0, x1 - x0, y1 - y0));
}

cv::Rect keep_sides_with_paper(const cv::Mat& img, cv::Rect box, const cv::Vec3d& paper) {
    int x = box.x, y = box.y, w = box.width, h = box.height;
    bool keep_left = is_paper(region(img, 0, y, x, y + h), paper);
    bool keep_right = is_paper(region(img, x + w, y, img.cols, y + h), paper);
    bool keep_top = is_paper(region(img, x, 0, x + w, y), paper);
    bool keep_bottom = is_paper(region(img, x, y + h, x + w, img.rows), paper);
    int left = keep_left ? 0 : x;
    int top = keep_top ? 0 : y;
    int right = keep_right ? img.cols : x + w;
    int bottom = keep_bottom ? img.rows : y + h;
    return {left, top, right - left, bottom - top};
}

cv::Mat remove_surroundings(const cv::Mat& crop, const std::vector<cv::Point>& sheet,
                            const std::vector<cv::Vec3b>& paper) {
    cv::Mat beside_sheet(crop.size(), CV_8U, cv::Scalar(1));
    std::vector<cv::Point> hull;
    cv::convexHull(sheet, hull);
    cv::fillPoly(beside_sheet, std::vector<std::vector<cv::Point>>{hull}, cv::Scalar(0));
    double paper_color[3];
    for (int b = 0; b < 3; ++b) {
        std::vector<int> v;
        v.reserve(paper.size());
        for (auto& p : paper) v.push_back(p[b]);
        paper_color[b] = median(v);
    }
    auto paper_chroma = median_chromaticity(paper);
    cv::Mat smooth;
    cv::blur(crop, smooth, cv::Size(7, 7));
    double paper_mean = (paper_color[0] + paper_color[1] + paper_color[2]) / 3.0;
    cv::Mat background(crop.size(), CV_8U, cv::Scalar(0));
    for (int y = 0; y < crop.rows; ++y) {
        for (int x = 0; x < crop.cols; ++x) {
            if (!beside_sheet.at<uint8_t>(y, x)) continue;
            auto p = smooth.at<cv::Vec3b>(y, x);
            float v0 = p[0] + 1.0f, v1 = p[1] + 1.0f, v2 = p[2] + 1.0f;
            float s = v0 + v1 + v2;
            double diff = std::abs(v0 / s - paper_chroma[0]) + std::abs(v1 / s - paper_chroma[1]) +
                          std::abs(v2 / s - paper_chroma[2]);
            bool bright = (p[0] + p[1] + p[2]) / 3.0 > 0.25 * paper_mean;
            if (bright && diff > max_chromaticity_difference) background.at<uint8_t>(y, x) = 1;
        }
    }
    cv::dilate(background, background, cv::Mat::ones(5, 5, CV_8U));
    cv::Mat result = crop.clone();
    cv::Vec3b fill(static_cast<uint8_t>(paper_color[0]), static_cast<uint8_t>(paper_color[1]),
                   static_cast<uint8_t>(paper_color[2]));
    for (int y = 0; y < crop.rows; ++y)
        for (int x = 0; x < crop.cols; ++x)
            if (background.at<uint8_t>(y, x) && beside_sheet.at<uint8_t>(y, x)) result.at<cv::Vec3b>(y, x) = fill;
    return result;
}

// ---------------------------------------------------------------- noise filtering

double estimate_noise(const cv::Mat& gray) {
    cv::Mat m = (cv::Mat_<double>(3, 3) << 1, -2, 1, -2, 4, -2, 1, -2, 1);
    cv::Mat f;
    cv::filter2D(gray, f, CV_64F, m);
    return cv::sum(cv::abs(f))[0] / (static_cast<double>(gray.rows) * gray.cols);
}

std::optional<cv::Mat> create_noise_grid(const cv::Mat& gray) {
    int H = gray.rows, W = gray.cols;
    int M = H / 20, N = W / 20;
    int gh = (H + M - 1) / M, gw = (W + N - 1) / N;
    std::vector<int> grid(static_cast<size_t>(gh) * gw);
    for (int i = 0, y1 = 0; y1 < H; ++i, y1 += M) {
        for (int j = 0, x1 = 0; x1 < W; ++j, x1 += N) {
            cv::Mat tile = gray(cv::Rect(x1, y1, std::min(N, W - x1), std::min(M, H - y1)));
            // numpy stores the float in a uint8 grid
            grid[i * gw + j] = static_cast<uint8_t>(static_cast<int64_t>(estimate_noise(tile)));
        }
    }
    cv::Mat mask(gray.size(), CV_8U, cv::Scalar(0));
    int filtered = 0, total = 0;
    for (int i = 0, y1 = 0; y1 < H; ++i, y1 += M) {
        for (int j = 0, x1 = 0; x1 < W; ++j, x1 += N) {
            int noise = grid[i * gw + j];
            bool neighbor = false;
            if (i > 0 && grid[(i - 1) * gw + j] > constants::image_noise_limit) neighbor = true;
            if (j > 0 && grid[i * gw + j - 1] > constants::image_noise_limit) neighbor = true;
            if (i < gh - 1 && grid[(i + 1) * gw + j] > constants::image_noise_limit) neighbor = true;
            if (j < gw - 1 && grid[i * gw + j + 1] > constants::image_noise_limit) neighbor = true;
            if (noise > constants::image_noise_limit && neighbor) {
                ++filtered;
            } else {
                mask(cv::Rect(x1, y1, std::min(N, W - x1), std::min(M, H - y1))).setTo(255);
            }
            ++total;
        }
    }
    if (static_cast<double>(filtered) / total > 0.5) {
        log("Would filter more than 50% of the image, skipping noise filtering");
        return std::nullopt;
    }
    if (filtered > 0) {
        log("Filtered " + std::to_string(filtered) + " of " + std::to_string(total) + " cells");
        return mask;
    }
    return std::nullopt;
}

cv::Mat masked(const cv::Mat& m, const cv::Mat& mask) {
    cv::Mat out;
    cv::bitwise_and(m, m, out, mask);
    return out;
}

InputPredictions filter_predictions(const InputPredictions& p) {
    cv::Mat staff255 = p.staff * 255;
    auto mask = create_noise_grid(staff255);
    if (!mask) return p;
    InputPredictions r;
    r.original = masked(p.original, *mask);
    r.preprocessed = masked(p.preprocessed, *mask);
    r.notehead = masked(p.notehead, *mask);
    r.symbols = masked(p.symbols, *mask);
    r.staff = masked(p.staff, *mask);
    r.clefs_keys = masked(p.clefs_keys, *mask);
    r.stems_rest = masked(p.stems_rest, *mask);
    return r;
}

// ---------------------------------------------------------------- segmentation

OnnxModel& segnet() {
    static std::unique_ptr<OnnxModel> m;
    if (!m) m = std::make_unique<OnnxModel>(model_path(model_files().segnet), true);
    return *m;
}

// image: grayscale; returns per pixel class (0..5)
cv::Mat segment(const cv::Mat& gray, int win = 320, int step = 320, int batch_size = 8) {
    const int h = gray.rows, w = gray.cols;
    const size_t plane = static_cast<size_t>(win) * win;
    std::vector<cv::Mat> data;  // argmax patches, CV_32S
    std::vector<float> batch;
    int in_batch = 0;
    auto run_batch = [&]() {
        auto out = segnet().run({{"input", Tensor::floats({in_batch, 3, win, win}, batch)}});
        const Tensor& t = out.begin()->second;
        const int classes = static_cast<int>(t.shape[1]);
        for (int b = 0; b < in_batch; ++b) {
            cv::Mat am(win, win, CV_32S);
            const float* base = t.f.data() + static_cast<size_t>(b) * classes * plane;
            for (size_t p = 0; p < plane; ++p) {
                int best = 0;
                float bv = base[p];
                for (int c = 1; c < classes; ++c) {
                    float v = base[c * plane + p];
                    if (v > bv) {
                        bv = v;
                        best = c;
                    }
                }
                am.ptr<int>()[p] = best;
            }
            data.push_back(am);
        }
        batch.clear();
        in_batch = 0;
    };
    for (int yl = 0; yl < std::max(h, win); yl += step) {
        int y = std::min(yl, h - win);
        for (int xl = 0; xl < std::max(w, win); xl += step) {
            int x = std::min(xl, w - win);
            // Patch filled with white where it exceeds the image, the same for all 3 channels
            std::vector<float> ch(plane, 255.0f);
            int y0 = std::max(y, 0), x0 = std::max(x, 0);
            int y1 = std::min(y + win, h), x1 = std::min(x + win, w);
            for (int yy = y0; yy < y1; ++yy) {
                const uint8_t* src = gray.ptr<uint8_t>(yy);
                for (int xx = x0; xx < x1; ++xx) ch[(yy - y0) * win + (xx - x0)] = src[xx];
            }
            for (int c = 0; c < 3; ++c) batch.insert(batch.end(), ch.begin(), ch.end());
            if (++in_batch == batch_size) run_batch();
        }
    }
    if (in_batch > 0) run_batch();

    cv::Mat recon(h, w, CV_32F, cv::Scalar(0)), weight(h, w, CV_32F, cv::Scalar(0));
    size_t idx = 0;
    for (int iy = 0; iy < h; iy += step) {
        int y = std::min(iy, h - win);
        int y0 = std::max(y, 0), y1 = std::min(y + win, h);
        for (int ix = 0; ix < w; ix += step) {
            int x = std::min(ix, w - win);
            int x0 = std::max(x, 0), x1 = std::min(x + win, w);
            const cv::Mat& p = data[idx++];
            for (int yy = 0; yy < y1 - y0; ++yy) {
                float* r = recon.ptr<float>(y0 + yy);
                float* wt = weight.ptr<float>(y0 + yy);
                const int* s = p.ptr<int>(yy);
                for (int xx = 0; xx < x1 - x0; ++xx) {
                    r[x0 + xx] += static_cast<float>(s[xx]);
                    wt[x0 + xx] += 1.0f;
                }
            }
        }
    }
    cv::Mat merged(h, w, CV_8U);
    for (int y = 0; y < h; ++y) {
        const float* r = recon.ptr<float>(y);
        const float* wt = weight.ptr<float>(y);
        for (int x = 0; x < w; ++x) {
            float wv = wt[x] == 0 ? 1.0f : wt[x];
            merged.at<uint8_t>(y, x) = static_cast<uint8_t>(static_cast<int>(r[x] / wv));
        }
    }
    return merged;
}

cv::Mat class_mask(const cv::Mat& merged, int c) {
    cv::Mat m = (merged == c);
    return m / 255;
}

struct SingleStaffs {
    InputPredictions predictions;
    PointMapping to_input_image;
    std::vector<StaffPtr> staffs;
};

SingleStaffs detect_single_staffs(const cv::Mat& input) {
    auto t0 = std::chrono::steady_clock::now();
    cv::Point top_left;
    cv::Mat image = autocrop_with_offset(input, top_left);
    cv::Size cropped = image.size();
    image = resize_image(image);
    cv::Mat preprocessed;
    {
        cv::Mat gray;
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        auto clahe = cv::createCLAHE(1.0, cv::Size(8, 8));
        clahe->apply(gray, preprocessed);
    }
    log("Preprocessing: " + std::to_string(seconds_since(t0)) + " s");
    t0 = std::chrono::steady_clock::now();
    cv::Mat merged = segment(preprocessed);
    log("Segnet: " + std::to_string(seconds_since(t0)) + " s");

    InputPredictions pred;
    pred.original = image;
    pred.preprocessed = preprocessed;
    pred.stems_rest = class_mask(merged, 1);
    pred.notehead = class_mask(merged, 2);
    pred.clefs_keys = class_mask(merged, 3);
    pred.staff = class_mask(merged, 4);
    pred.symbols = class_mask(merged, 5);

    double scale_x = static_cast<double>(preprocessed.cols) / cropped.width;
    double scale_y = static_cast<double>(preprocessed.rows) / cropped.height;
    double ox = top_left.x, oy = top_left.y;
    PointMapping to_input = [=](Point2 p) { return Point2{p.first / scale_x + ox, p.second / scale_y + oy}; };

    pred = filter_predictions(pred);
    pred.staff = make_lines_stronger(pred.staff, cv::Size(1, 2));

    auto noteheads = create_bounding_ellipses(pred.notehead, false, SizeLimit{4, 4});
    auto staff_fragments = create_rotated_bounding_boxes(pred.staff, true, SizeLimit{5, 1}, SizeLimit{10000, 100});
    auto clefs_keys = create_rotated_bounding_boxes(pred.clefs_keys, false, SizeLimit{20, 40}, SizeLimit{1000, 1000});
    auto stems_rest = create_rotated_bounding_boxes(pred.stems_rest);
    cv::Mat bar_line_img = prepare_bar_line_image(pred.stems_rest);
    auto bar_lines = create_rotated_bounding_boxes(bar_line_img, true, SizeLimit{1, 5});

    staff_fragments = break_wide_fragments(staff_fragments);
    log("Found " + std::to_string(staff_fragments.size()) + " staff line fragments");

    auto noteheads_with_stems = combine_noteheads_with_stems(noteheads, stems_rest);
    log("Found " + std::to_string(noteheads_with_stems.size()) + " noteheads");
    double average_note_head_height;
    if (!noteheads_with_stems.empty()) {
        std::vector<double> hs;
        for (auto& n : noteheads_with_stems) hs.push_back(n.notehead.size.second);
        average_note_head_height = median(hs);
    } else {
        auto unit = estimate_unit_size_from_clefs(staff_fragments, clefs_keys);
        if (!unit) throw NoStaffDetectedError("No noteheads or clefs found");
        average_note_head_height = *unit;
    }

    std::vector<BoundingEllipse> all_noteheads;
    std::vector<RotatedBoundingBox> all_stems;
    for (auto& n : noteheads_with_stems) {
        all_noteheads.push_back(n.notehead);
        if (n.stem) all_stems.push_back(*n.stem);
    }
    std::vector<RotatedBoundingBox> bar_lines_or_rests;
    for (auto& l : bar_lines)
        if (!l.is_overlapping_with_any(all_noteheads) && !l.is_overlapping_with_any(all_stems))
            bar_lines_or_rests.push_back(l);
    auto bar_line_boxes = detect_bar_lines(bar_lines_or_rests, average_note_head_height);
    log("Found " + std::to_string(bar_line_boxes.size()) + " bar lines");

    auto staffs = detect_staff(pred.staff, staff_fragments, clefs_keys, bar_line_boxes, &pred.symbols);
    if (staffs.empty()) throw NoStaffDetectedError("No staffs found");
    add_bar_lines_to_staffs(staffs, bar_line_boxes);
    add_notes_to_staffs(staffs, noteheads_with_stems, pred.notehead);
    return {pred, to_input, staffs};
}

}  // namespace

cv::Mat resize_image(const cv::Mat& image) {
    const int target_width = 1920;
    int w = image.cols, h = image.rows;
    if (w == target_width) return image;
    double ratio = static_cast<double>(target_width) / w;
    int tw = target_width;
    int th = static_cast<int>(pyround(h * ratio));
    if (tw == w && th == h) return image;
    cv::Mat src = image.isContinuous() ? image : image.clone();
    cv::Mat tmp = tw != w ? resample_horizontal(src, tw) : src;
    return th != h ? resample_vertical(tmp, th) : tmp;
}

cv::Mat autocrop_with_offset(const cv::Mat& img, cv::Point& top_left) {
    top_left = {0, 0};
    cv::Mat gray;
    cv::cvtColor(img, gray, cv::COLOR_BGR2GRAY);
    // Histogram of the first (blue) channel
    std::vector<int> hist(256, 0);
    for (int y = 0; y < img.rows; ++y) {
        const uint8_t* p = img.ptr<uint8_t>(y);
        for (int x = 0; x < img.cols; ++x) hist[p[x * 3]]++;
    }
    int dominant = static_cast<int>(std::max_element(hist.begin(), hist.end()) - hist.begin());
    cv::Mat thresh;
    cv::threshold(gray, thresh, dominant - 30, 255, cv::THRESH_BINARY);
    cv::Mat morph;
    cv::morphologyEx(thresh, morph, cv::MORPH_CLOSE, cv::Mat::ones(7, 7, CV_8U));
    cv::morphologyEx(morph, morph, cv::MORPH_ERODE, cv::Mat::ones(9, 9, CV_8U));
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(morph, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    double area_thresh = 0.0;
    const std::vector<cv::Point>* big = nullptr;
    for (auto& c : contours) {
        double a = cv::contourArea(c);
        if (a > area_thresh) {
            area_thresh = a;
            big = &c;
        }
    }
    if (!big) return img;
    cv::Rect r = cv::boundingRect(*big);
    int page_width = img.cols, page_height = img.rows;
    if (r.width < page_width * 0.25 || r.height < page_height * 0.25) return img;
    std::vector<cv::Vec3b> paper;
    int counter = 0;
    for (int y = r.y; y < r.y + r.height; ++y)
        for (int x = r.x; x < r.x + r.width; ++x)
            if (thresh.at<uint8_t>(y, x) > 0) {
                if (counter % 10 == 0) paper.push_back(img.at<cv::Vec3b>(y, x));
                ++counter;
            }
    if (paper.empty()) return img;
    auto paper_chroma = median_chromaticity(paper);
    int margin = std::max(5, std::max(page_width, page_height) / 100);
    int x0 = std::max(0, r.x - margin), y0 = std::max(0, r.y - margin);
    int x1 = std::min(page_width, r.x + r.width + margin), y1 = std::min(page_height, r.y + r.height + margin);
    cv::Rect box = keep_sides_with_paper(img, cv::Rect(x0, y0, x1 - x0, y1 - y0), paper_chroma);
    if (box == cv::Rect(0, 0, page_width, page_height)) return img;
    cv::Mat crop = img(box);
    std::vector<cv::Point> sheet;
    for (auto& p : *big) sheet.emplace_back(p.x - box.x, p.y - box.y);
    top_left = {box.x, box.y};
    return remove_surroundings(crop, sheet, paper);
}

std::vector<std::vector<EncodedSymbol>> read_page(const cv::Mat& bgr) {
    auto t0 = std::chrono::steady_clock::now();
    auto single = detect_single_staffs(bgr);
    log("Staff detection: " + std::to_string(seconds_since(t0)) + " s");
    auto staffs = join_pieces_with_model(single.predictions, single.staffs);
    auto multi = group_staffs_with_model(single.predictions, staffs);
    multi = repair_systems(multi);
    log("Found " + std::to_string(multi.size()) + " systems");
    t0 = std::chrono::steady_clock::now();
    auto result = parse_staffs(multi, single.predictions.preprocessed, single.to_input_image);
    log("Staff parsing: " + std::to_string(seconds_since(t0)) + " s");
    return result;
}

std::string recognize_page(const cv::Mat& bgr, const std::string& title) {
    return generate_music_xml(read_page(bgr), title);
}

}  // namespace homr
