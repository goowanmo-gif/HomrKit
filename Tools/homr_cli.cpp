// Command line test tool for the homr C++ port.
// Usage: homr_cli <model_dir> <image> [<output.musicxml>]
#include <chrono>
#include <fstream>
#include <iostream>

#include <opencv2/imgcodecs.hpp>

#include "homr/homr.hpp"
#include "homr/onnx.hpp"

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: homr_cli <model_dir> <image> [<output.musicxml>]\n";
        return 2;
    }
    homr::set_model_directory(argv[1]);
    cv::Mat img = cv::imread(argv[2], cv::IMREAD_COLOR);
    if (img.empty()) {
        std::cerr << "Cannot read " << argv[2] << "\n";
        return 1;
    }
    auto t0 = std::chrono::steady_clock::now();
    try {
        std::string xml = homr::recognize_page(img);
        double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        std::cerr << "Total: " << s << " s\n";
        if (argc > 3) {
            std::ofstream(argv[3]) << xml;
        } else {
            std::cout << xml;
        }
    } catch (const std::exception& e) {
        std::cerr << "Error: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
