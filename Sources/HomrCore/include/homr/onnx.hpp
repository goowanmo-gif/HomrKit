// Thin wrapper around ONNX Runtime used by the homr port.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

namespace homr {

struct Tensor {
    std::vector<int64_t> shape;
    std::vector<float> f;      // float32 data
    std::vector<int64_t> i;    // int64 data
    bool is_int = false;
    static Tensor floats(std::vector<int64_t> shape, std::vector<float> data) {
        Tensor t;
        t.shape = std::move(shape);
        t.f = std::move(data);
        return t;
    }
    static Tensor ints(std::vector<int64_t> shape, std::vector<int64_t> data) {
        Tensor t;
        t.shape = std::move(shape);
        t.i = std::move(data);
        t.is_int = true;
        return t;
    }
};

class OnnxModel {
public:
    // use_coreml: try the CoreML execution provider (Apple only)
    explicit OnnxModel(const std::string& path, bool use_coreml = false);
    ~OnnxModel();
    // Inputs by name. float16 model inputs/outputs are converted automatically.
    std::map<std::string, Tensor> run(const std::map<std::string, Tensor>& inputs,
                                      const std::vector<std::string>& outputs = {});
    std::vector<std::string> output_names() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Where the model files are (set by the app before recognition).
void set_model_directory(const std::string& dir);
std::string model_path(const std::string& file_name);

}  // namespace homr
