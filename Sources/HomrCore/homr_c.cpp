// C interface of the homr C++ port. Based on homr (https://github.com/liebharc/homr),
// licensed under AGPL-3.0 with the homr app permission (see LICENSE and LICENSE_EXCEPTION.md).
#include "../capi/homr_c.h"

#include <cstdlib>
#include <cstring>
#include <mutex>
#include <opencv2/imgproc.hpp>

#include "homr/common.hpp"
#include "homr/homr.hpp"
#include "homr/onnx.hpp"

namespace homr {
void set_logger(std::function<void(const std::string&)> f);
}

namespace {
std::mutex g_mutex;  // the models are shared, one page at a time

char* dup(const std::string& s) {
    char* out = static_cast<char*>(std::malloc(s.size() + 1));
    if (out) std::memcpy(out, s.c_str(), s.size() + 1);
    return out;
}
}  // namespace

extern "C" void homr_set_model_directory(const char* path) { homr::set_model_directory(path ? path : "."); }

extern "C" void homr_set_logger(void (*logger)(const char*)) {
    if (!logger) {
        homr::set_logger(nullptr);
        return;
    }
    homr::set_logger([logger](const std::string& m) { logger(m.c_str()); });
}

extern "C" char* homr_recognize(const uint8_t* pixels, int width, int height, int bytes_per_row, int rgba,
                                int* no_staff, char** error) {
    if (no_staff) *no_staff = 0;
    if (error) *error = nullptr;
    try {
        cv::Mat src(height, width, CV_8UC4, const_cast<uint8_t*>(pixels), static_cast<size_t>(bytes_per_row));
        cv::Mat bgr;
        cv::cvtColor(src, bgr, rgba ? cv::COLOR_RGBA2BGR : cv::COLOR_BGRA2BGR);
        std::lock_guard<std::mutex> lock(g_mutex);
        return dup(homr::recognize_page(bgr));
    } catch (const homr::NoStaffDetectedError& e) {
        if (no_staff) *no_staff = 1;
        if (error) *error = dup(e.what());
    } catch (const std::exception& e) {
        if (error) *error = dup(e.what());
    } catch (...) {
        if (error) *error = dup("unknown error");
    }
    return nullptr;
}

extern "C" void homr_free(char* text) { std::free(text); }
