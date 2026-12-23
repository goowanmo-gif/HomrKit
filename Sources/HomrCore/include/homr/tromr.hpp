// Port of homr/transformer (Staff2Score, encoder and decoder inference)
#pragma once

#include "homr/model.hpp"
#include "homr/vocabulary.hpp"

namespace homr {

struct ModelFiles {
    std::string segnet = "segnet_308_fp16.onnx";
    std::string encoder = "encoder_617_int8.onnx";
    std::string decoder = "decoder_617.onnx";
};
ModelFiles& model_files();

constexpr int TROMR_MAX_HEIGHT = 256;
constexpr int TROMR_MAX_WIDTH = 1280;

// staff_image: 256 x 1280 grayscale canvas
std::vector<EncodedSymbol> tromr_predict(const cv::Mat& staff_image);
std::vector<EncodedSymbol> parse_staff_tromr(const Staff& staff, const cv::Mat& staff_image);
std::vector<EncodedSymbol> read_numbers(const cv::Mat& gray, std::vector<EncodedSymbol> symbols, const Staff& staff);
// Moves the coordinates of the notes onto their noteheads (staff and symbols in canvas coordinates)
void move_to_noteheads(std::vector<EncodedSymbol>& symbols, const Staff& staff);
std::vector<EncodedSymbol> restore_unmarked_triplets(const std::vector<EncodedSymbol>& symbols);

}  // namespace homr
