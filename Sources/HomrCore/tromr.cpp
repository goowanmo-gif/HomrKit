#include <cmath>
// Port of homr/transformer/staff2score.py, encoder_inference.py and decoder_inference.py
#include "homr/tromr.hpp"

#if __has_include(<onnxruntime_cxx_api.h>)
#include <onnxruntime_cxx_api.h>
#else
#include <onnxruntime/onnxruntime_cxx_api.h>  // onnxruntime.xcframework (framework headers)
#endif

#include "homr/onnx.hpp"

namespace homr {

ModelFiles& model_files() {
    static ModelFiles f;
    return f;
}

namespace {

constexpr int MAX_SEQ_LEN = 608;
constexpr int EOS_TOKEN = 2;
constexpr int DECODER_DEPTH = 8, HEADS = 8, HEAD_DIM = 64;

Ort::Env& ort_env() {
    static Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "homr-tromr");
    return e;
}

struct Decoder {
    std::unique_ptr<Ort::Session> session;
    Decoder() {
        Ort::SessionOptions o;
        o.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
        session = std::make_unique<Ort::Session>(ort_env(), model_path(model_files().decoder).c_str(), o);
    }
};

int argmax_last(const Ort::Value& v) {
    auto info = v.GetTensorTypeAndShapeInfo();
    auto shape = info.GetShape();
    int64_t n = shape.back();
    size_t total = info.GetElementCount();
    const float* p = v.GetTensorData<float>() + (total - n);
    int best = 0;
    for (int k = 1; k < n; ++k)
        if (p[k] > p[best]) best = k;
    return best;
}

// Softmax probability of the most likely class
double max_probability(const Ort::Value& v) {
    auto info = v.GetTensorTypeAndShapeInfo();
    int64_t n = info.GetShape().back();
    size_t total = info.GetElementCount();
    const float* p = v.GetTensorData<float>() + (total - n);
    float mx = p[0];
    for (int k = 1; k < n; ++k) mx = std::max(mx, p[k]);
    double sum = 0;
    for (int k = 0; k < n; ++k) sum += std::exp(static_cast<double>(p[k] - mx));
    return 1.0 / sum;
}

}  // namespace

std::vector<EncodedSymbol> tromr_predict(const cv::Mat& image) {
    static std::unique_ptr<OnnxModel> encoder;
    static std::unique_ptr<Decoder> decoder;
    if (!encoder) encoder = std::make_unique<OnnxModel>(model_path(model_files().encoder));
    if (!decoder) decoder = std::make_unique<Decoder>();

    // ConvertToArray
    std::vector<float> x(image.rows * image.cols);
    for (int y = 0; y < image.rows; ++y)
        for (int c = 0; c < image.cols; ++c) {
            double v = image.at<uchar>(y, c) / 255.0;
            x[y * image.cols + c] = (float)((v - 0.7931) / 0.1738);
        }
    auto enc = encoder->run({{"input", Tensor::floats({1, 1, image.rows, image.cols}, x)}});
    std::vector<float> context = enc["output"].f;
    auto cshape = enc["output"].shape;  // 1 x 1280 x 512
    int64_t dim = cshape[2];

    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<std::string> in_names = {"rhythms", "pitchs", "lifts", "articulations", "slurs", "context", "cache_len"};
    std::vector<std::string> out_names = {"out_rhythms", "out_pitchs", "out_lifts", "out_positions",
                                          "out_articulations", "out_slurs", "attention"};
    for (int i = 0; i < DECODER_DEPTH * 4; ++i) {
        in_names.push_back("cache_in" + std::to_string(i));
        out_names.push_back("cache_out" + std::to_string(i));
    }
    std::vector<const char*> in_c, out_c;
    for (auto& s : in_names) in_c.push_back(s.c_str());
    for (auto& s : out_names) out_c.push_back(s.c_str());

    std::vector<Ort::Value> cache;
    std::vector<float> empty;
    int64_t cache_shape[4] = {1, HEADS, 0, HEAD_DIM};
    for (int i = 0; i < DECODER_DEPTH * 4; ++i)
        cache.push_back(Ort::Value::CreateTensor<float>(mem, empty.data(), 0, cache_shape, 4));

    const auto& vr = vocab_rhythm();
    const auto& vp = vocab_pitch();
    const auto& vl = vocab_lift();
    const auto& va = vocab_articulation();
    const auto& vs = vocab_slur();
    const auto& vpos = vocab_position();

    int64_t last_r = 1, last_p = 0, last_l = 0, last_a = 0, last_s = 0;
    std::vector<EncodedSymbol> symbols;
    for (int step = 0; step < MAX_SEQ_LEN; ++step) {
        std::vector<Ort::Value> inputs;
        int64_t tok_shape[2] = {1, 1};
        int64_t vals[5] = {last_r, last_p, last_l, last_a, last_s};
        for (int k = 0; k < 5; ++k) inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, &vals[k], 1, tok_shape, 2));
        int64_t ctx_len = step == 0 ? cshape[1] : 1;
        int64_t ctx_shape[3] = {1, ctx_len, dim};
        inputs.push_back(Ort::Value::CreateTensor<float>(mem, context.data(), (size_t)(ctx_len * dim), ctx_shape, 3));
        int64_t cl = step;
        int64_t cl_shape[1] = {1};
        inputs.push_back(Ort::Value::CreateTensor<int64_t>(mem, &cl, 1, cl_shape, 1));
        for (auto& c : cache) inputs.push_back(std::move(c));
        auto outs = decoder->session->Run(Ort::RunOptions{nullptr}, in_c.data(), inputs.data(), inputs.size(),
                                          out_c.data(), out_c.size());
        cache.clear();
        for (size_t k = 7; k < outs.size(); ++k) cache.push_back(std::move(outs[k]));

        int r = argmax_last(outs[0]), p = argmax_last(outs[1]), l = argmax_last(outs[2]);
        int pos = argmax_last(outs[3]), a = argmax_last(outs[4]), s = argmax_last(outs[5]);
        if (r == EOS_TOKEN) break;
        const float* att = outs[6].GetTensorData<float>();
        EncodedSymbol sym(vr[r], vp[p], vl[l], va[a], vs[s], vpos[pos]);
        sym.coordinates = std::make_pair((double)att[0], (double)att[1]);
        sym.confidence = std::min({max_probability(outs[0]), max_probability(outs[1]), max_probability(outs[2])});
        symbols.push_back(sym);
        last_r = r;
        last_p = p;
        last_l = l;
        last_a = a;
        last_s = s;
    }
    return symbols;
}

std::vector<EncodedSymbol> parse_staff_tromr(const Staff& staff, const cv::Mat& staff_image) {
    auto result = tromr_predict(staff_image);
    if (staff.is_grandstaff) return result;
    std::vector<EncodedSymbol> r;
    for (auto& s : result)
        if (is_upper_or_has_no_position(s.position)) r.push_back(s);
    return r;
}

}  // namespace homr
