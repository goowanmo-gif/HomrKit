// Port of homr/transformer/vocabulary.py
#pragma once

#include <string>
#include <vector>

#include "homr/common.hpp"

namespace homr {

struct Fraction {
    long long n = 0, d = 1;
    Fraction() = default;
    Fraction(long long num, long long den = 1);
    Fraction operator+(const Fraction& o) const { return Fraction(n * o.d + o.n * d, d * o.d); }
    Fraction operator-(const Fraction& o) const { return Fraction(n * o.d - o.n * d, d * o.d); }
    Fraction operator*(const Fraction& o) const { return Fraction(n * o.n, d * o.d); }
    Fraction operator/(const Fraction& o) const { return Fraction(n * o.d, d * o.n); }
    bool operator<(const Fraction& o) const { return n * o.d < o.n * d; }
    bool operator>(const Fraction& o) const { return o < *this; }
    bool operator<=(const Fraction& o) const { return !(o < *this); }
    bool operator>=(const Fraction& o) const { return !(*this < o); }
    bool operator==(const Fraction& o) const { return n == o.n && d == o.d; }
    bool operator!=(const Fraction& o) const { return !(*this == o); }
    double value() const { return (double)n / (double)d; }
};

extern const char* const NONOTE;  // "."
extern const char* const EMPTY;   // "_"

const std::vector<std::string>& vocab_rhythm();
const std::vector<std::string>& vocab_pitch();
const std::vector<std::string>& vocab_lift();
const std::vector<std::string>& vocab_articulation();
const std::vector<std::string>& vocab_slur();
const std::vector<std::string>& vocab_position();

struct SymbolDuration {
    Fraction base_duration;
    int dots = 0;
    long long actual_notes = 1, normal_notes = 1;
    Fraction fraction;
    long long kern = 0;
    SymbolDuration(Fraction base, int dots, long long actual, long long normal, long long kern);
};

SymbolDuration kern_to_symbol_duration(const std::string& kern);

bool starts_with(const std::string& s, const std::string& p);
bool contains(const std::string& s, const std::string& p);
bool is_lower_position(const std::string& p);
inline bool is_upper_or_has_no_position(const std::string& p) { return !is_lower_position(p); }
bool has_rhythm_symbol_a_position(const std::string& rhythm);
std::vector<std::string> split(const std::string& s, char sep);
std::string join(const std::vector<std::string>& parts, const std::string& sep);
std::vector<std::string> split_articulations(const std::string& a);
std::pair<std::string, std::string> split_slur_and_beam(const std::string& v);
int octaves_of_clef(const std::string& clef);
int octaves_of_shift(const std::string& shift);
std::string transpose_octaves(const std::string& pitch, int octaves);

struct EncodedSymbol {
    std::string rhythm, pitch = ".", lift = ".", articulation = ".", slur = ".", position = ".";
    std::optional<std::pair<double, double>> coordinates;
    std::optional<std::pair<double, double>> image_coordinates;
    // Probability of the decoder's choice (lowest of rhythm, pitch and lift), 1 when not from the decoder.
    double confidence = 1.0;

    EncodedSymbol() = default;
    explicit EncodedSymbol(std::string r, std::string p = ".", std::string l = ".", std::string a = ".",
                           std::string s = ".", std::string pos = ".")
        : rhythm(std::move(r)), pitch(std::move(p)), lift(std::move(l)), articulation(std::move(a)),
          slur(std::move(s)), position(std::move(pos)) {}
    static EncodedSymbol with_position(std::string r, std::string pos) {
        EncodedSymbol e(std::move(r));
        e.position = std::move(pos);
        return e;
    }

    bool is_tuplet() const;
    EncodedSymbol remove_tuplet() const;
    EncodedSymbol change_lift(const std::string& l) const {
        auto r = *this;
        r.lift = l;
        return r;
    }
    EncodedSymbol to_upper_position() const;
    bool is_valid() const;
    EncodedSymbol add_articulations(const std::vector<std::string>& a) const;
    EncodedSymbol add_slurs(const std::vector<std::string>& s) const;
    std::pair<std::vector<std::string>, EncodedSymbol> strip_articulations(const std::vector<std::string>& rm,
                                                                           bool remove_all = false) const;
    std::pair<std::vector<std::string>, EncodedSymbol> strip_slurs(const std::vector<std::string>& rm,
                                                                    bool remove_all = false) const;
    SymbolDuration get_duration() const;
    std::string str() const;
    bool operator==(const EncodedSymbol& o) const {
        return rhythm == o.rhythm && pitch == o.pitch && lift == o.lift && articulation == o.articulation &&
               slur == o.slur && position == o.position;
    }
    // Python __lt__: str(self) > str(other)
    bool operator<(const EncodedSymbol& o) const { return str() > o.str(); }
};

bool is_beamable(const EncodedSymbol& s);

using Chord = std::vector<EncodedSymbol>;
std::vector<Chord> group_into_chords(const std::vector<EncodedSymbol>& symbols);
std::vector<EncodedSymbol> flatten_chords(const std::vector<Chord>& chords);
std::vector<EncodedSymbol> remove_duplicated_symbols(const std::vector<EncodedSymbol>& symbols,
                                                     bool cleanup_tuplets = true);
std::vector<Chord> sort_token_chords(const std::vector<EncodedSymbol>& symbols, bool keep_chord_symbol = false);

}  // namespace homr
