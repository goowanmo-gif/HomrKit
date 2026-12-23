// Port of homr/transformer/vocabulary.py
#include "homr/vocabulary.hpp"

#include <map>
#include <numeric>
#include <regex>
#include <stdexcept>

namespace homr {

const char* const NONOTE = ".";
const char* const EMPTY = "_";

static const std::vector<std::string> DYNAMICS_MODIFIER = {"piu",    "dolce",    "poco",    "espress", "subito",
                                                           "atempo", "leggiero", "pocopiu", "sempre"};
static const std::vector<std::string> BEAMS = {"beamStart", "beamContinue", "beamStop"};

Fraction::Fraction(long long num, long long den) {
    if (den == 0) throw std::runtime_error("Fraction with zero denominator");
    if (den < 0) {
        num = -num;
        den = -den;
    }
    long long g = std::gcd(num < 0 ? -num : num, den);
    if (g == 0) g = 1;
    n = num / g;
    d = den / g;
}

SymbolDuration::SymbolDuration(Fraction base, int dts, long long actual, long long normal, long long k)
    : base_duration(base), dots(dts), kern(k) {
    Fraction an(actual, normal);
    actual_notes = an.n;
    normal_notes = an.d;
    Fraction dur = base;
    Fraction add = dur / Fraction(2);
    for (int i = 0; i < dots; ++i) {
        dur = dur + add;
        add = add / Fraction(2);
    }
    if (actual_notes != normal_notes) dur = dur * Fraction(normal_notes, actual_notes);
    fraction = dur;
}

static long long prior_power_of_two(long long n) {
    if (n < 1) return 1;
    long long p = 1;
    while (p * 2 <= n) p *= 2;
    return p;
}

SymbolDuration kern_to_symbol_duration(const std::string& kern) {
    if (!kern.empty() && kern.back() == 'm') return SymbolDuration(Fraction(1), 0, 1, 1, 4);
    size_t i = 0;
    while (i < kern.size() && isdigit((unsigned char)kern[i])) i++;
    std::string base_str = kern.substr(0, i), rest = kern.substr(i);
    long long base = base_str.empty() ? 4 : std::stoll(base_str);
    int dots = (int)std::count(rest.begin(), rest.end(), '.');
    if (kern.find('G') != std::string::npos) return SymbolDuration(Fraction(0), dots, 1, 1, base);
    if (base == 0) return SymbolDuration(Fraction(1), dots, 1, 1, base);
    if ((base & (base - 1)) == 0) return SymbolDuration(Fraction(1, base), dots, 1, 1, base);
    long long normal = prior_power_of_two(base);
    return SymbolDuration(Fraction(1, normal), dots, base, normal, normal);
}

bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }
bool contains(const std::string& s, const std::string& p) { return s.find(p) != std::string::npos; }
bool is_lower_position(const std::string& p) { return starts_with(p, "lower"); }
bool has_rhythm_symbol_a_position(const std::string& r) {
    return starts_with(r, "note") || starts_with(r, "rest") || starts_with(r, "clef") || starts_with(r, "dynamic") ||
           starts_with(r, "octaveShift");
}

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> r;
    std::string cur;
    for (char c : s) {
        if (c == sep) {
            r.push_back(cur);
            cur.clear();
        } else {
            cur += c;
        }
    }
    r.push_back(cur);
    return r;
}

std::string join(const std::vector<std::string>& parts, const std::string& sep) {
    std::string r;
    for (size_t i = 0; i < parts.size(); ++i) {
        if (i) r += sep;
        r += parts[i];
    }
    return r;
}

std::vector<std::string> split_articulations(const std::string& a) {
    std::vector<std::string> parts;
    for (auto& p : split(a, '_'))
        if (!p.empty()) parts.push_back(p);
    std::vector<std::string> result;
    size_t i = 0;
    while (i < parts.size()) {
        if (parts[i] == "dynamic" && i + 1 < parts.size() &&
            std::find(DYNAMICS_MODIFIER.begin(), DYNAMICS_MODIFIER.end(), parts[i + 1]) != DYNAMICS_MODIFIER.end()) {
            result.push_back("dynamic_" + parts[i + 1]);
            i += 2;
        } else {
            result.push_back(parts[i]);
            i += 1;
        }
    }
    return result;
}

std::pair<std::string, std::string> split_slur_and_beam(const std::string& v) {
    if (v == NONOTE || v == EMPTY) return {v, EMPTY};
    std::vector<std::string> beams, slurs;
    for (auto& p : split(v, '_')) {
        if (std::find(BEAMS.begin(), BEAMS.end(), p) != BEAMS.end()) beams.push_back(p);
        else slurs.push_back(p);
    }
    std::string s = join(slurs, "_");
    return {s.empty() ? EMPTY : s, beams.empty() ? EMPTY : beams[0]};
}

int octaves_of_clef(const std::string& c) {
    if (c.size() >= 4 && c.compare(c.size() - 4, 4, "_8vb") == 0) return -1;
    if (c.size() >= 4 && c.compare(c.size() - 4, 4, "_8va") == 0) return 1;
    return 0;
}
int octaves_of_shift(const std::string& s) {
    if (s == "octaveShift_8va") return 1;
    if (s == "octaveShift_8vb") return -1;
    return 0;
}
std::string transpose_octaves(const std::string& p, int o) {
    if (o == 0 || p.size() != 2 || !isdigit((unsigned char)p[1])) return p;
    return std::string(1, p[0]) + std::to_string((p[1] - '0') + o);
}

bool EncodedSymbol::is_tuplet() const { return remove_tuplet().rhythm != rhythm; }

EncodedSymbol EncodedSymbol::remove_tuplet() const {
    static const std::regex re("^(note|rest)_(\\d+)(.*)");
    std::smatch m;
    if (!std::regex_search(rhythm, m, re) || m[3] == "m") return *this;
    long long d = std::stoll(m[2]);
    if (d % 3 == 0) d = d / 3 * 2;
    else if (d % 5 == 0) d = d / 5 * 4;
    else if (d % 7 == 0) d = d / 7 * 4;
    else return *this;
    auto r = *this;
    r.rhythm = m[1].str() + "_" + std::to_string(d) + m[3].str();
    return r;
}

EncodedSymbol EncodedSymbol::to_upper_position() const {
    if (is_upper_or_has_no_position(position)) return *this;
    auto r = *this;
    size_t p = r.position.find("lower");
    while (p != std::string::npos) {
        r.position.replace(p, 5, "upper");
        p = r.position.find("lower", p + 5);
    }
    return r;
}

bool EncodedSymbol::is_valid() const {
    bool hp = has_rhythm_symbol_a_position(rhythm);
    for (auto* s : {&lift, &articulation, &pitch, &slur, &position})
        if ((*s != NONOTE) != hp) return false;
    return true;
}

EncodedSymbol EncodedSymbol::add_articulations(const std::vector<std::string>& a) const {
    auto all = a;
    auto mine = split_articulations(articulation);
    all.insert(all.end(), mine.begin(), mine.end());
    std::sort(all.begin(), all.end());
    auto r = *this;
    r.articulation = join(all, "_");
    return r;
}

EncodedSymbol EncodedSymbol::add_slurs(const std::vector<std::string>& s) const {
    auto all = s;
    for (auto& p : split(slur, '_'))
        if (!p.empty()) all.push_back(p);
    std::sort(all.begin(), all.end());
    auto r = *this;
    r.slur = join(all, "_");
    return r;
}

std::pair<std::vector<std::string>, EncodedSymbol> EncodedSymbol::strip_articulations(
    const std::vector<std::string>& rm, bool remove_all) const {
    if (articulation == NONOTE && !has_rhythm_symbol_a_position(rhythm)) return {{}, *this};
    std::vector<std::string> stripped, remaining;
    for (auto& a : split_articulations(articulation)) {
        if (remove_all || std::find(rm.begin(), rm.end(), a) != rm.end()) stripped.push_back(a);
        else remaining.push_back(a);
    }
    auto r = *this;
    r.articulation = remaining.empty() ? EMPTY : join(remaining, "_");
    return {stripped, r};
}

std::pair<std::vector<std::string>, EncodedSymbol> EncodedSymbol::strip_slurs(const std::vector<std::string>& rm,
                                                                               bool remove_all) const {
    if (slur == NONOTE && !has_rhythm_symbol_a_position(rhythm)) return {{}, *this};
    std::vector<std::string> stripped, remaining;
    for (auto& s : split(slur, '_')) {
        if (s.empty()) continue;
        if (remove_all || std::find(rm.begin(), rm.end(), s) != rm.end()) stripped.push_back(s);
        else remaining.push_back(s);
    }
    auto r = *this;
    r.slur = remaining.empty() ? EMPTY : join(remaining, "_");
    return {stripped, r};
}

SymbolDuration EncodedSymbol::get_duration() const {
    if (!(starts_with(rhythm, "note") || starts_with(rhythm, "rest"))) return SymbolDuration(Fraction(0), 0, 1, 1, 1);
    auto parts = split(rhythm, '_');
    return kern_to_symbol_duration(parts.size() > 1 ? parts[1] : "");
}

std::string EncodedSymbol::str() const {
    return rhythm + " " + pitch + " " + lift + " " + articulation + " " + slur + " " + position;
}

bool is_beamable(const EncodedSymbol& s) { return starts_with(s.rhythm, "note") && s.get_duration().kern >= 8; }

std::vector<Chord> group_into_chords(const std::vector<EncodedSymbol>& symbols) {
    std::vector<Chord> chords;
    bool in_chord = false;
    for (auto& s : symbols) {
        if (s.rhythm == "chord") in_chord = true;
        else if (in_chord && !chords.empty()) {
            chords.back().push_back(s);
            in_chord = false;
        } else {
            chords.push_back({s});
        }
    }
    return chords;
}

std::vector<EncodedSymbol> flatten_chords(const std::vector<Chord>& chords) {
    std::vector<EncodedSymbol> r;
    for (auto& c : chords) {
        bool in_chord = false;
        for (auto& s : c) {
            if (in_chord) r.emplace_back("chord");
            r.push_back(s);
            in_chord = true;
        }
    }
    return r;
}

namespace {
using Measure = std::vector<Chord>;

std::vector<Measure> group_into_measures(const std::vector<Chord>& chords) {
    std::vector<Measure> ms;
    Measure cur;
    for (auto& c : chords) {
        cur.push_back(c);
        if (!c.empty() && (contains(c[0].rhythm, "barline") || contains(c[0].rhythm, "repeat"))) {
            ms.push_back(cur);
            cur.clear();
        }
    }
    if (!cur.empty()) ms.push_back(cur);
    return ms;
}

Fraction duration_of_measure(const Measure& m) {
    Fraction total(0);
    for (auto& c : m) {
        Fraction d(0);
        for (auto& s : c)
            if (starts_with(s.rhythm, "note") || starts_with(s.rhythm, "rest")) {
                auto f = s.get_duration().fraction;
                if (f > Fraction(0) && (f < d || d == Fraction(0))) d = f;
            }
        total = total + d;
    }
    return total;
}

std::vector<Chord> fix_over_eager_tuplets(const std::vector<Chord>& chords) {
    auto ms = group_into_measures(chords);
    std::vector<Fraction> ds;
    for (auto& m : ms) ds.push_back(duration_of_measure(m));
    Fraction typical(0);
    if (!ds.empty()) {
        auto s = ds;
        std::stable_sort(s.begin(), s.end());
        typical = s[s.size() / 2];
    }
    std::vector<Chord> out;
    for (size_t i = 0; i < ms.size(); ++i) {
        bool remove = duration_of_measure(ms[i]) < typical;
        for (auto& c : ms[i]) {
            if (!remove) {
                out.push_back(c);
                continue;
            }
            Chord nc;
            for (auto& s : c) nc.push_back(s.remove_tuplet());
            out.push_back(nc);
        }
    }
    return out;
}

std::vector<Chord> only_keep_lower_staff_if_clef(const std::vector<Chord>& chords) {
    bool has_lower = false;
    size_t line_start = 0;
    std::vector<Chord> all;
    for (size_t i = 0; i < chords.size(); ++i) {
        auto& c = chords[i];
        for (auto& s : c)
            if (s.rhythm == "newline") {
                has_lower = false;
                line_start = i + 1;
                break;
            }
        Chord r;
        for (auto& s : c) {
            if (has_lower) r.push_back(s);
            else if ((long)i - (long)line_start < 5 && starts_with(s.rhythm, "clef") && is_lower_position(s.position)) {
                has_lower = true;
                r.push_back(s);
            } else {
                r.push_back(s.to_upper_position());
            }
        }
        all.push_back(r);
    }
    return all;
}

Chord remove_duplicated_pitches(const Chord& c) {
    if (c.size() <= 1 || !(starts_with(c[0].rhythm, "note") || starts_with(c[0].rhythm, "rest"))) return c;
    std::map<std::string, EncodedSymbol> by;
    std::vector<std::string> order;
    for (auto& s : c) {
        std::string key = s.pitch + " " + s.position;
        if (by.count(key)) {
            // homr stores the longer symbol under another key, which is never read
            continue;
        }
        by[key] = s;
        order.push_back(key);
    }
    Chord r;
    for (auto& k : order) r.push_back(by[k]);
    return r;
}

std::vector<Chord> remove_redundant_signs(const std::vector<Chord>& chords) {
    std::string cu, cl, key, time;
    std::vector<Chord> out;
    for (auto& c : chords) {
        Chord r;
        for (auto& s : c) {
            if (starts_with(s.rhythm, "clef")) {
                if (is_upper_or_has_no_position(s.position)) {
                    if (s.rhythm != cu) {
                        cu = s.rhythm;
                        r.push_back(s);
                    }
                } else if (s.rhythm != cl) {
                    cl = s.rhythm;
                    r.push_back(s);
                }
            } else if (starts_with(s.rhythm, "keySignature")) {
                if (s.rhythm != key) {
                    key = s.rhythm;
                    r.push_back(s);
                }
            } else if (starts_with(s.rhythm, "timeSignature")) {
                if (s.rhythm != time) {
                    time = s.rhythm;
                    r.push_back(s);
                }
            } else {
                r.push_back(s);
            }
        }
        out.push_back(r);
    }
    return out;
}
}  // namespace

std::vector<EncodedSymbol> remove_duplicated_symbols(const std::vector<EncodedSymbol>& symbols, bool cleanup) {
    auto chords = group_into_chords(symbols);
    if (cleanup) {
        chords = fix_over_eager_tuplets(chords);
        chords = only_keep_lower_staff_if_clef(chords);
    }
    for (auto& c : chords) c = remove_duplicated_pitches(c);
    chords = remove_redundant_signs(chords);
    return flatten_chords(chords);
}

std::vector<Chord> sort_token_chords(const std::vector<EncodedSymbol>& symbols, bool keep) {
    std::vector<Chord> chords;
    bool in_chord = false;
    for (auto& s : symbols) {
        if (s.rhythm == "chord") in_chord = true;
        else if (in_chord && !chords.empty()) {
            if (keep) chords.back().emplace_back("chord");
            chords.back().push_back(s);
            in_chord = false;
        } else {
            chords.push_back({s});
        }
    }
    for (auto& c : chords) std::stable_sort(c.begin(), c.end());
    return chords;
}

}  // namespace homr
