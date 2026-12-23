#include "homr/onnx.hpp"

#include <cstring>
#include <stdexcept>

#if __has_include(<onnxruntime_cxx_api.h>)
#include <onnxruntime_cxx_api.h>
#else
#include <onnxruntime/onnxruntime_cxx_api.h>  // onnxruntime Swift package
#endif
#include <unordered_map>
#if defined(__APPLE__)
#include <TargetConditionals.h>
// The CoreML execution provider fails in the iOS Simulator (no MPSGraph engine) and the
// segmentation output comes back empty, so the simulator runs on the CPU only.
#if !TARGET_OS_SIMULATOR
#define HOMR_HAS_COREML 1
#endif
#endif

namespace homr {

static std::string g_model_dir = ".";
void set_model_directory(const std::string& dir) { g_model_dir = dir; }
std::string model_path(const std::string& f) { return g_model_dir + "/" + f; }

static Ort::Env& env() {
    static Ort::Env e(ORT_LOGGING_LEVEL_WARNING, "homr");
    return e;
}

// IEEE half conversion
static uint16_t f2h(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000;
    int32_t exp = ((x >> 23) & 0xff) - 127 + 15;
    uint32_t mant = x & 0x7fffff;
    if (((x >> 23) & 0xff) == 0xff) return (uint16_t)(sign | 0x7c00 | (mant ? 0x200 : 0));
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant |= 0x800000;
        uint32_t shift = 14 - exp;
        uint32_t h = mant >> shift;
        uint32_t rem = mant & ((1u << shift) - 1);
        uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (h & 1))) h++;
        return (uint16_t)(sign | h);
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00);
    uint32_t h = sign | (exp << 10) | (mant >> 13);
    uint32_t rem = mant & 0x1fff;
    if (rem > 0x1000 || (rem == 0x1000 && (h & 1))) h++;
    return (uint16_t)h;
}

static float h2f(uint16_t h) {
    uint32_t sign = (h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t x;
    if (exp == 0) {
        if (mant == 0) x = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3ff;
            x = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        x = sign | 0x7f800000 | (mant << 13);
    } else {
        x = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &x, 4);
    return f;
}

struct OnnxModel::Impl {
    std::unique_ptr<Ort::Session> session;
    std::vector<std::string> in_names, out_names;
    std::map<std::string, ONNXTensorElementDataType> in_types, out_types;
};

OnnxModel::OnnxModel(const std::string& path, bool use_coreml) : impl_(new Impl) {
    Ort::SessionOptions opts;
    opts.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
#ifdef HOMR_HAS_COREML
    if (use_coreml) {
        std::unordered_map<std::string, std::string> po{{"ModelFormat", "MLProgram"}, {"MLComputeUnits", "CPUAndGPU"}};
        try {
            opts.AppendExecutionProvider("CoreML", po);
        } catch (...) {
        }
    }
#else
    (void)use_coreml;
#endif
    impl_->session = std::make_unique<Ort::Session>(env(), path.c_str(), opts);
    Ort::AllocatorWithDefaultOptions alloc;
    for (size_t k = 0; k < impl_->session->GetInputCount(); ++k) {
        auto n = impl_->session->GetInputNameAllocated(k, alloc);
        impl_->in_names.push_back(n.get());
        impl_->in_types[n.get()] = impl_->session->GetInputTypeInfo(k).GetTensorTypeAndShapeInfo().GetElementType();
    }
    for (size_t k = 0; k < impl_->session->GetOutputCount(); ++k) {
        auto n = impl_->session->GetOutputNameAllocated(k, alloc);
        impl_->out_names.push_back(n.get());
        impl_->out_types[n.get()] = impl_->session->GetOutputTypeInfo(k).GetTensorTypeAndShapeInfo().GetElementType();
    }
}

OnnxModel::~OnnxModel() = default;

std::vector<std::string> OnnxModel::output_names() const { return impl_->out_names; }

std::map<std::string, Tensor> OnnxModel::run(const std::map<std::string, Tensor>& inputs,
                                             const std::vector<std::string>& outputs) {
    auto mem = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> values;
    std::vector<const char*> names;
    std::vector<std::vector<uint16_t>> halves;
    halves.reserve(inputs.size());
    for (auto& [name, t] : inputs) {
        names.push_back(name.c_str());
        auto type = impl_->in_types.at(name);
        if (t.is_int) {
            values.push_back(Ort::Value::CreateTensor<int64_t>(mem, const_cast<int64_t*>(t.i.data()), t.i.size(),
                                                               t.shape.data(), t.shape.size()));
        } else if (type == ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16) {
            halves.emplace_back(t.f.size());
            for (size_t k = 0; k < t.f.size(); ++k) halves.back()[k] = f2h(t.f[k]);
            values.push_back(Ort::Value::CreateTensor(mem, halves.back().data(), halves.back().size() * 2,
                                                      t.shape.data(), t.shape.size(), type));
        } else {
            values.push_back(Ort::Value::CreateTensor<float>(mem, const_cast<float*>(t.f.data()), t.f.size(),
                                                             t.shape.data(), t.shape.size()));
        }
    }
    auto outs = outputs.empty() ? impl_->out_names : outputs;
    std::vector<const char*> onames;
    for (auto& o : outs) onames.push_back(o.c_str());
    auto res = impl_->session->Run(Ort::RunOptions{nullptr}, names.data(), values.data(), values.size(),
                                   onames.data(), onames.size());
    std::map<std::string, Tensor> out;
    for (size_t k = 0; k < res.size(); ++k) {
        auto info = res[k].GetTensorTypeAndShapeInfo();
        Tensor t;
        t.shape = info.GetShape();
        size_t n = info.GetElementCount();
        switch (info.GetElementType()) {
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: {
                const float* p = res[k].GetTensorData<float>();
                t.f.assign(p, p + n);
                break;
            }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT16: {
                const uint16_t* p = reinterpret_cast<const uint16_t*>(res[k].GetTensorRawData());
                t.f.resize(n);
                for (size_t q = 0; q < n; ++q) t.f[q] = h2f(p[q]);
                break;
            }
            case ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: {
                const int64_t* p = res[k].GetTensorData<int64_t>();
                t.i.assign(p, p + n);
                t.is_int = true;
                break;
            }
            default:
                throw std::runtime_error("Unsupported output type");
        }
        out[outs[k]] = std::move(t);
    }
    return out;
}

}  // namespace homr
