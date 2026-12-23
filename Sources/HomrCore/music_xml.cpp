// Port of homr/music_xml_generator.py and homr/music_xml (tokens, builder, passes, writer).
// Dynamics, articulations, ornaments, stems, beams and tuplet brackets are left out:
// the app only needs the notes, their timing, ties and the measure structure.
#include <cstdio>
#include <map>
#include <set>
#include <sstream>
#include <variant>

#include "homr/vocabulary.hpp"

namespace homr {
namespace {

// ---------- model.py ----------
struct XPitch {
    std::string step, octave;
    std::optional<int> alter;
    std::string key() const { return step + "|" + (alter ? std::to_string(*alter) : "") + "|" + octave; }
};

struct XNote {
    int staff = 1, voice = 1;
    std::optional<XPitch> pitch;
    bool is_chord = false, is_grace = false, is_measure_rest = false;
    std::optional<long long> duration;
    std::optional<std::string> type;
    int dots = 0;
    std::optional<std::string> accidental;
    std::optional<std::pair<long long, long long>> time_modification;
    std::optional<std::string> position;
    std::vector<std::string> ties;
    std::vector<std::string> slurs;  // types: start/stop
    std::optional<std::pair<long, long>> image_position;
    double confidence = 1.0;
    long long start = 0;
    long long end() const { return start + (duration ? *duration : 0); }
    bool is_rest() const { return !pitch; }
    bool is_second_voice() const { return position && !position->empty() && position->back() == '2'; }
};

struct XClef {
    int staff;
    std::string sign, line;
    int octave_change;
    long long time = 0;
};
struct XKey {
    int fifths;
    long long time = 0;
};
struct XTime {
    std::string beats, beat_type;
    long long time = 0;
};
struct XMultipleRest {
    long long measures;
    long long time = 0;
};
struct XStaffDetails {
    int staff;
    bool print_object;
    long long time = 0;
};
struct XOctaveShift {
    int staff;
    std::string type, placement;
    long long time = 0;
};
struct XNewSystem {
    long long time = 0;
};
struct XBarline {
    std::string location;
    std::optional<std::string> style;
    std::optional<std::pair<std::string, int>> ending;
    std::optional<std::string> repeat;
    bool has_repeat = false;
};

using Item = std::variant<std::shared_ptr<XNote>, XClef, XKey, XTime, XMultipleRest, XStaffDetails, XOctaveShift,
                          XNewSystem, std::shared_ptr<XBarline>>;

bool is_attribute(const Item& i) {
    return std::holds_alternative<XClef>(i) || std::holds_alternative<XKey>(i) || std::holds_alternative<XTime>(i) ||
           std::holds_alternative<XMultipleRest>(i) || std::holds_alternative<XStaffDetails>(i);
}
long long item_time(const Item& i) {
    if (auto n = std::get_if<std::shared_ptr<XNote>>(&i)) return (*n)->start;
    if (auto c = std::get_if<XClef>(&i)) return c->time;
    if (auto c = std::get_if<XKey>(&i)) return c->time;
    if (auto c = std::get_if<XTime>(&i)) return c->time;
    if (auto c = std::get_if<XMultipleRest>(&i)) return c->time;
    if (auto c = std::get_if<XStaffDetails>(&i)) return c->time;
    if (auto c = std::get_if<XOctaveShift>(&i)) return c->time;
    if (auto c = std::get_if<XNewSystem>(&i)) return c->time;
    return 0;
}

struct XMeasure {
    int number;
    std::vector<Item> items;
    bool is_rest_filler = false;
    std::vector<std::shared_ptr<XNote>> notes() const {
        std::vector<std::shared_ptr<XNote>> r;
        for (auto& i : items)
            if (auto n = std::get_if<std::shared_ptr<XNote>>(&i)) r.push_back(*n);
        return r;
    }
    bool has_notes() const {
        for (auto& i : items)
            if (std::holds_alternative<std::shared_ptr<XNote>>(i)) return true;
        return false;
    }
    std::vector<std::vector<std::shared_ptr<XNote>>> chords() const {
        std::vector<std::vector<std::shared_ptr<XNote>>> r;
        for (auto& n : notes()) {
            if (n->is_chord && !r.empty()) r.back().push_back(n);
            else r.push_back({n});
        }
        return r;
    }
    long long end() const {
        long long e = 0;
        for (auto& n : notes()) e = std::max(e, n->end());
        return e;
    }
    std::shared_ptr<XBarline> barline(const std::string& loc) {
        for (auto& i : items)
            if (auto b = std::get_if<std::shared_ptr<XBarline>>(&i))
                if ((*b)->location == loc) return *b;
        auto b = std::make_shared<XBarline>();
        b->location = loc;
        items.push_back(b);
        return b;
    }
};

struct XPart {
    std::string id;
    bool has_two_staves;
    std::vector<XMeasure> measures;
    long long divisions = 0;
};

// ---------- tokens.py ----------
bool is_timed(const EncodedSymbol& s) { return starts_with(s.rhythm, "note") || starts_with(s.rhythm, "rest"); }
Fraction length(const EncodedSymbol& s) { return s.get_duration().fraction; }

struct SymbolChord {
    std::vector<EncodedSymbol> symbols;
    Fraction start;
    std::string rhythm() const { return symbols.empty() ? "" : symbols[0].rhythm; }
    bool is_barline() const { return contains(rhythm(), "barline") || contains(rhythm(), "repeat"); }
    bool is_multi_rest() const {
        auto r = rhythm();
        return symbols.size() == 1 && starts_with(r, "rest") && !r.empty() && r.back() == 'm';
    }
    bool is_notes() const { return !symbols.empty() && is_timed(symbols[0]) && !is_multi_rest(); }
    std::vector<EncodedSymbol> timed() const {
        std::vector<EncodedSymbol> r;
        for (auto& s : symbols)
            if (is_timed(s) && length(s) > Fraction(0)) r.push_back(s);
        return r;
    }
    std::vector<SymbolChord> into_positions() const {
        std::vector<std::pair<std::string, std::vector<EncodedSymbol>>> buckets;
        for (auto& s : symbols) {
            bool found = false;
            for (auto& b : buckets)
                if (b.first == s.position) {
                    b.second.push_back(s);
                    found = true;
                }
            if (!found) buckets.push_back({s.position, {s}});
        }
        std::vector<SymbolChord> chords;
        for (auto& b : buckets) chords.push_back(SymbolChord{b.second, start});
        std::stable_sort(chords.begin(), chords.end(), [](const SymbolChord& a, const SymbolChord& b) {
            auto all_rest = [](const SymbolChord& c) {
                for (auto& s : c.symbols)
                    if (!starts_with(s.rhythm, "rest")) return false;
                return true;
            };
            return (int)!all_rest(a) < (int)!all_rest(b);
        });
        return chords;
    }
};

std::vector<std::vector<EncodedSymbol>> split_mixed_chord(const std::vector<EncodedSymbol>& symbols) {
    std::vector<EncodedSymbol> notes, others, after;
    for (auto& s : symbols) (is_timed(s) ? notes : others).push_back(s);
    if (notes.empty() || notes.size() == symbols.size()) return {symbols};
    for (auto& s : others)
        if (contains(s.rhythm, "barline") || contains(s.rhythm, "repeat")) after.push_back(s);
    std::vector<std::pair<std::string, std::vector<EncodedSymbol>>> before;
    for (auto& s : others) {
        if (std::find(after.begin(), after.end(), s) != after.end()) continue;
        std::string kind = split(split(s.rhythm, '_')[0], '/')[0];
        bool found = false;
        for (auto& b : before)
            if (b.first == kind) {
                b.second.push_back(s);
                found = true;
            }
        if (!found) before.push_back({kind, {s}});
    }
    auto rank = [](const std::string& k) {
        if (k == "clef") return 0;
        if (k == "keySignature") return 1;
        if (k == "timeSignature") return 2;
        return 3;
    };
    std::stable_sort(before.begin(), before.end(), [&](auto& a, auto& b) { return rank(a.first) < rank(b.first); });
    std::vector<std::vector<EncodedSymbol>> r;
    for (auto& b : before) r.push_back(b.second);
    r.push_back(notes);
    for (auto& s : after) r.push_back({s});
    return r;
}

std::vector<SymbolChord> group_chords(const std::vector<EncodedSymbol>& voice) {
    std::vector<SymbolChord> groups;
    for (auto& c : sort_token_chords(voice)) groups.push_back(SymbolChord{c, Fraction(0)});
    // split_mixed_chords
    std::vector<SymbolChord> result;
    bool split_barline = false;
    for (auto& g : groups) {
        auto parts = split_mixed_chord(g.symbols);
        if (split_barline && g.is_barline() && parts.size() == 1) {
            if (g.rhythm() == "barline" && result.back().rhythm() != "barline") {
                split_barline = false;
                continue;
            }
            result.pop_back();
        }
        for (auto& p : parts) result.push_back(SymbolChord{p, Fraction(0)});
        split_barline = parts.size() > 1 && result.back().is_barline();
    }
    // _set_start_times
    Fraction time(0);
    std::vector<Fraction> sounding;
    std::map<std::string, Fraction> voice_free;
    for (auto& g : result) {
        if (g.is_barline()) {
            g.start = time;
            time = Fraction(0);
            sounding.clear();
            voice_free.clear();
            continue;
        }
        auto timed = g.is_notes() ? g.timed() : std::vector<EncodedSymbol>{};
        Fraction free(0);
        for (auto& s : timed) {
            auto it = voice_free.find(s.position);
            free = std::max(free, it == voice_free.end() ? Fraction(0) : it->second);
        }
        time = std::max(time, free);
        std::vector<Fraction> keep;
        for (auto& e : sounding)
            if (e > time) keep.push_back(e);
        sounding = keep;
        g.start = time;
        if (timed.empty()) continue;
        auto sorted = timed;
        std::stable_sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) { return length(a) > length(b); });
        for (auto& s : sorted) voice_free[s.position] = time + length(s);
        for (auto& s : timed) sounding.push_back(time + length(s));
        time = *std::min_element(sounding.begin(), sounding.end());
        keep.clear();
        for (auto& e : sounding)
            if (e > time) keep.push_back(e);
        sounding = keep;
    }
    return result;
}

long long lcm(long long a, long long b) { return a / std::gcd(a, b) * b; }

// np.median on fractions, converted back with Fraction(float)
Fraction median_fraction(std::vector<Fraction> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    if (n % 2 == 1) return v[n / 2];
    // numpy computes the mean of two floats; Fraction(float) is exact for those
    double m = (v[n / 2 - 1].value() + v[n / 2].value()) / 2;
    // exact binary fraction
    int exp;
    double mant = std::frexp(m, &exp);
    long long num = (long long)std::ldexp(mant, 53);
    int e = exp - 53;
    if (e >= 0) return Fraction(num << e, 1);
    long long den = 1;
    while (e < 0 && (num % 2 == 0)) {
        num /= 2;
        e++;
    }
    if (-e > 60) return Fraction((long long)std::llround(m * 1e6), 1000000);
    den = 1LL << (-e);
    return Fraction(num, den);
}

struct Division {
    long long division;
    std::vector<Fraction> lengths;
    Fraction leading;
};

Division division_and_measure_lengths(const std::vector<SymbolChord>& groups) {
    long long division = 4;
    for (auto& g : groups)
        if (g.is_notes())
            for (auto& s : g.timed()) division = lcm(division, length(s).d);
    std::vector<std::vector<Fraction>> segments(1);
    std::vector<Fraction> leading;
    bool has_ts = false;
    Fraction end(0);
    for (auto& g : groups) {
        if (starts_with(g.rhythm(), "timeSignature")) {
            if (end > Fraction(0)) {
                segments.back().push_back(end);
                end = Fraction(0);
            }
            if (has_ts) segments.emplace_back();
            else leading = segments[0];
            has_ts = true;
        } else if (g.is_barline()) {
            if (end > Fraction(0)) segments.back().push_back(end);
            end = Fraction(0);
        } else if (g.is_notes()) {
            for (auto& s : g.timed()) end = std::max(end, g.start + length(s));
        }
    }
    if (end > Fraction(0)) segments.back().push_back(end);
    std::vector<Fraction> all;
    for (auto& s : segments) all.insert(all.end(), s.begin(), s.end());
    if (all.empty()) return Division{division, std::vector<Fraction>(segments.size(), Fraction(1)), Fraction(1)};
    std::vector<Fraction> result;
    Fraction following = median_fraction(all);
    for (auto it = segments.rbegin(); it != segments.rend(); ++it) {
        if (!it->empty()) following = median_fraction(*it);
        result.push_back(following);
    }
    std::reverse(result.begin(), result.end());
    Fraction lead = leading.empty() ? result[0] : median_fraction(leading);
    return Division{division, result, lead};
}

std::pair<long long, long long> time_signature_of(const std::string& rhythm, Fraction ml) {
    std::string rest = rhythm.substr(std::string("timeSignature").size());
    auto parts = split(rest, '/');
    long long den = std::stoll(parts[1]);
    if (!parts[0].empty()) return {std::stoll(parts[0]), den};
    for (long long c : {den, 2 * den, 4 * den}) {
        Fraction beats = ml * Fraction(c);
        if (beats.d == 1 && c <= 16) return {std::max(beats.n, 1LL), c};
    }
    return {std::max((long long)pyround_int((ml * Fraction(den)).value()), 1LL), den};
}

// ---------- builder.py ----------
int get_staff(const EncodedSymbol& s) { return is_lower_position(s.position) ? 2 : 1; }
int xml_voice(int staff, int layer) { return (staff - 1) * 4 + layer + 1; }

std::string kind_of(const SymbolChord& g) {
    auto& s = g.symbols[0];
    auto& r = s.rhythm;
    if (starts_with(r, "note") || starts_with(r, "rest"))
        return g.symbols.size() == 1 && !r.empty() && r.back() == 'm' ? "multi_rest" : "notes";
    if (r == "measureRest" || r == "newline") return r;
    for (auto p : {"clef", "keySignature", "timeSignature"})
        if (starts_with(r, p)) return p;
    if (g.is_barline()) return "barline";
    if (starts_with(r, "voltaStart") || starts_with(r, "voltaStop") || starts_with(r, "voltaDiscontinue"))
        return "volta";
    if (starts_with(r, "octaveShift")) return "octave_shift";
    return "unsupported";
}

const std::map<long long, std::string>& duration_names() {
    static const std::map<long long, std::string> m{{0, "breve"}, {1, "whole"},  {2, "half"},  {4, "quarter"},
                                                    {8, "eighth"}, {16, "16th"}, {32, "32nd"}, {64, "64th"},
                                                    {128, "128th"}};
    return m;
}

int lift_to_alter(const std::string& l) {
    if (l == "N") return 0;
    if (l == "#") return 1;
    if (l == "##") return 2;
    if (l == "b") return -1;
    if (l == "bb") return -2;
    return 0;
}

class PartBuilder {
public:
    PartBuilder(const std::vector<EncodedSymbol>& voice, XPart& part) : part_(part) {
        groups_ = group_chords(voice);
        auto d = division_and_measure_lengths(groups_);
        division_ = d.division;
        nominators_ = d.lengths;
        leading_ = d.leading;
        nominator_ = leading_;
        measure_ = XMeasure{1, {}, false};
        part.divisions = division_ / 4;
        lower_shown_.push_back(false);
        for (auto& g : groups_) {
            if (kind_of(g) == "newline") lower_shown_.push_back(false);
            else
                for (auto& s : g.symbols)
                    if (is_lower_position(s.position)) lower_shown_.back() = true;
        }
    }

    void build() {
        show_lower_staff();
        for (size_t i = 0; i < groups_.size(); ++i) {
            auto& g = groups_[i];
            time_ = divisions(g.start, 0);
            auto k = kind_of(g);
            if (k == "notes") on_notes(g);
            else if (k == "multi_rest") on_multi_rest(g);
            else if (k == "measureRest") on_measure_rest(g);
            else if (k == "newline") on_newline(i);
            else if (k == "clef") on_clef(g);
            else if (k == "keySignature") measure_.items.push_back(XKey{std::stoi(split(g.rhythm(), '_')[1]), time_});
            else if (k == "timeSignature") on_time(g);
            else if (k == "barline") on_barline(g);
            else if (k == "volta") on_volta(g);
            else if (k == "octave_shift") for (auto& s : g.symbols) octave_shift(s);
        }
        auto& ms = part_.measures;
        if (measure_.has_notes() || ms.empty()) {
            stop_octave_shifts(measure_);
            close_measure();
        } else {
            stop_octave_shifts(ms.back());
        }
        bool has_time = false;
        for (auto& i : ms[0].items)
            if (std::holds_alternative<XTime>(i)) has_time = true;
        if (!has_time) {
            auto [b, t] = time_signature_of("timeSignature/4", leading_);
            ms[0].items.push_back(XTime{std::to_string(b), std::to_string(t), 0});
        }
    }

private:
    XPart& part_;
    std::vector<SymbolChord> groups_;
    long long division_;
    std::vector<Fraction> nominators_;
    Fraction leading_, nominator_;
    long long beats_ = 4 * 16;
    size_t ts_no_ = 0;
    int volta_number_ = 1, last_volta_measure_ = -10;
    std::map<int, int> clef_octaves_, shift_octaves_;
    long long time_ = 0;
    long long rest_measures_ = 0;
    XMeasure measure_{1, {}, false};
    std::vector<bool> lower_shown_;
    size_t system_no_ = 0;

    long long divisions(Fraction d, long long minimum = 1) {
        Fraction f = d * Fraction(division_);
        long long v = f.n / f.d;  // int() truncates toward zero
        return std::max(minimum, v);
    }

    void show_lower_staff() {
        if (!part_.has_two_staves) return;
        bool shown = lower_shown_[std::min(system_no_, lower_shown_.size() - 1)];
        if (system_no_ > 0 && shown == lower_shown_[system_no_ - 1]) return;
        if (system_no_ == 0) measure_.items.push_back(XNewSystem{time_});
        measure_.items.push_back(XStaffDetails{2, shown, time_});
        if (system_no_ == 0 && !shown) {
            for (auto& g : groups_) {
                std::vector<EncodedSymbol> lower;
                for (auto& s : g.symbols)
                    if (starts_with(s.rhythm, "clef") && get_staff(s) == 2) lower.push_back(s);
                if (!lower.empty()) {
                    on_clef(SymbolChord{lower, g.start});
                    break;
                }
            }
        }
    }

    void close_measure() {
        mark_whole_measure_rests();
        part_.measures.push_back(measure_);
        int number = measure_.number;
        for (long long k = 0; k < rest_measures_; ++k) {
            number++;
            XMeasure filler{number, {}, true};
            add_measure_rests(filler);
            part_.measures.push_back(filler);
        }
        rest_measures_ = 0;
        measure_ = XMeasure{number + 1, {}, false};
    }

    XMeasure* close_or_reuse() {
        if (measure_.has_notes()) return &measure_;
        return part_.measures.empty() ? nullptr : &part_.measures.back();
    }

    void on_notes(const SymbolChord& g) {
        for (auto& c : g.into_positions())
            for (auto& n : note_chord(c)) measure_.items.push_back(n);
    }

    void on_multi_rest(const SymbolChord& g) {
        for (auto& i : measure_.items)
            if (std::holds_alternative<XMultipleRest>(i)) return;
        std::string r = split(g.symbols[0].rhythm, '_')[1];
        r.erase(std::remove(r.begin(), r.end(), 'm'), r.end());
        long long d = std::stoll(r);
        measure_.items.push_back(XMultipleRest{d, time_});
        if (d > 0) {
            add_measure_rests(measure_);
            rest_measures_ = d - 1;
        }
    }

    void on_measure_rest(const SymbolChord& g) {
        auto s = g.symbols;
        std::stable_sort(s.begin(), s.end(), [](auto& a, auto& b) { return get_staff(a) < get_staff(b); });
        for (auto& r : s) measure_.items.push_back(measure_rest(get_staff(r)));
    }

    void on_newline(size_t index) {
        stop_octave_shifts(measure_);
        if (index != groups_.size() - 1) {
            measure_.items.push_back(XNewSystem{time_});
            system_no_++;
            show_lower_staff();
        }
    }

    void on_clef(const SymbolChord& g) {
        for (auto& c : g.symbols) {
            if (!starts_with(c.rhythm, "clef")) continue;
            std::string sl = split(c.rhythm, '_')[1];
            int oct = octaves_of_clef(c.rhythm);
            int staff = get_staff(c);
            measure_.items.push_back(XClef{staff, sl.substr(0, 1), sl.substr(1, 1), oct, time_});
            clef_octaves_[staff] = oct;
        }
    }

    void on_time(const SymbolChord& g) {
        nominator_ = nominators_[std::min(ts_no_, nominators_.size() - 1)];
        ts_no_++;
        auto [b, d] = time_signature_of(g.symbols[0].rhythm, nominator_);
        beats_ = b;
        nominator_ = Fraction(b, d);
        measure_.items.push_back(XTime{std::to_string(b), std::to_string(d), time_});
    }

    static void add_repeat(XBarline& b, const std::string& dir) {
        if (b.has_repeat) return;
        b.repeat = dir;
        b.has_repeat = true;
    }

    void on_barline(const SymbolChord& g) {
        std::string r = g.rhythm();
        std::optional<std::vector<std::string>> right;  // "style:..." or "repeat:..."
        std::vector<std::string> left;
        if (r == "repeatStart") left = {"repeat:forward"};
        else if (r == "repeatEnd") right = std::vector<std::string>{"repeat:backward"};
        else if (r == "repeatEndStart") {
            right = std::vector<std::string>{"repeat:backward"};
            left = {"repeat:forward"};
        } else if (r == "barline") right = std::vector<std::string>{};
        else {
            std::string style = r == "bolddoublebarline" ? "heavy-heavy" : "light-light";
            right = std::vector<std::string>{"style:" + style};
        }
        auto apply = [&](XBarline& b, const std::vector<std::string>& signs) {
            for (auto& s : signs) {
                if (starts_with(s, "repeat:")) add_repeat(b, s.substr(7));
                else b.style = s.substr(6);
            }
        };
        if (right) {
            bool empty_pickup = contains(r, "barline") && part_.measures.empty();
            XMeasure* ending = empty_pickup ? &measure_ : close_or_reuse();
            if (ending && !right->empty()) apply(*ending->barline("right"), *right);
            if (ending == &measure_) close_measure();
        } else if (measure_.has_notes()) {
            close_measure();
        }
        if (!left.empty()) apply(*measure_.barline("left"), left);
    }

    void on_volta(const SymbolChord& g) {
        if (starts_with(g.rhythm(), "voltaStart")) {
            volta_number_ = measure_.number == last_volta_measure_ + 1 ? volta_number_ + 1 : 1;
            measure_.barline("left")->ending = std::make_pair(std::string("start"), volta_number_);
            return;
        }
        XMeasure* stopped = close_or_reuse();
        if (stopped) {
            last_volta_measure_ = stopped->number;
            std::string kind = starts_with(g.rhythm(), "voltaStop") ? "stop" : "discontinue";
            stopped->barline("right")->ending = std::make_pair(kind, volta_number_);
        }
    }

    void octave_shift(const EncodedSymbol& s) {
        int staff = get_staff(s);
        if (shift_octaves_[staff] != 0) {
            measure_.items.push_back(XOctaveShift{staff, "stop", "above", time_});
            shift_octaves_[staff] = 0;
        }
        if (s.rhythm == "octaveShiftStop") return;
        int o = octaves_of_shift(s.rhythm);
        if (o == 0) return;
        measure_.items.push_back(XOctaveShift{staff, o > 0 ? "down" : "up", o > 0 ? "above" : "below", time_});
        shift_octaves_[staff] = o;
    }

    void stop_octave_shifts(XMeasure& m) {
        for (auto& [staff, o] : shift_octaves_)
            if (o != 0) m.items.push_back(XOctaveShift{staff, "stop", "above", m.end()});
        shift_octaves_.clear();
    }

    std::shared_ptr<XNote> measure_rest(int staff) {
        auto n = std::make_shared<XNote>();
        n->staff = staff;
        n->voice = 1;
        n->is_measure_rest = true;
        n->duration = divisions(nominator_);
        return n;
    }

    void mark_whole_measure_rests() {
        std::set<int> staffs;
        auto notes = measure_.notes();
        for (auto& n : notes) staffs.insert(n->staff);
        for (int staff : staffs) {
            std::vector<std::shared_ptr<XNote>> on;
            for (auto& n : notes)
                if (n->staff == staff && !n->is_grace) on.push_back(n);
            if (on.size() != 1) continue;
            auto& r = on[0];
            if (r->is_rest() && r->type == std::string("whole") && r->dots == 0 && !r->time_modification) {
                r->is_measure_rest = true;
                r->start = 0;
                r->duration = divisions(nominator_);
            }
        }
    }

    void add_measure_rests(XMeasure& m) {
        m.items.push_back(measure_rest(1));
        if (part_.has_two_staves) m.items.push_back(measure_rest(2));
    }

    std::vector<std::shared_ptr<XNote>> note_chord(const SymbolChord& chord) {
        long long start = divisions(chord.start, 0);
        // _group_notes: by duration, sorted
        Fraction maxd(0);
        bool first = true;
        for (auto& n : chord.symbols) {
            auto d = n.get_duration().fraction;
            if (first || d > maxd) maxd = d;
            first = false;
        }
        std::vector<std::pair<Fraction, std::vector<EncodedSymbol>>> groups;
        for (auto& n : chord.symbols) {
            Fraction d = n.get_duration().fraction;
            if (contains(n.rhythm, "G")) d = Fraction(0);
            else if (d.n == 0) d = maxd;
            bool found = false;
            for (auto& g : groups)
                if (g.first == d) {
                    g.second.push_back(n);
                    found = true;
                }
            if (!found) groups.push_back({d, {n}});
        }
        std::stable_sort(groups.begin(), groups.end(), [](auto& a, auto& b) { return a.first < b.first; });
        std::vector<std::shared_ptr<XNote>> result;
        for (size_t layer = 0; layer < groups.size(); ++layer) {
            std::vector<EncodedSymbol> notes, rests;
            for (auto& n : groups[layer].second)
                (n.pitch == EMPTY || n.pitch == NONOTE ? rests : notes).push_back(n);
            for (size_t i = 0; i < notes.size(); ++i) result.push_back(note(notes[i], (int)layer, i > 0, start));
            if (!rests.empty() && groups[layer].first > Fraction(0))
                result.push_back(note(rests[0], (int)layer, false, start));
        }
        return result;
    }

    std::shared_ptr<XNote> note(const EncodedSymbol& s, int layer, bool is_chord, long long start) {
        int staff = get_staff(s);
        auto d = s.get_duration();
        auto n = std::make_shared<XNote>();
        n->staff = staff;
        n->voice = xml_voice(staff, layer);
        n->is_chord = is_chord;
        n->start = start;
        n->is_grace = contains(s.rhythm, "G");
        n->position = s.position;
        if (s.pitch == EMPTY) {
            n->is_measure_rest = d.fraction.n == 0;
        } else if (s.pitch != NONOTE) {
            int oct = clef_octaves_[staff] + shift_octaves_[staff];
            std::string sounding = transpose_octaves(s.pitch, oct);
            n->pitch = XPitch{sounding.substr(0, 1), sounding.substr(1), std::nullopt};
            if (s.lift != NONOTE && s.lift != EMPTY) n->pitch->alter = lift_to_alter(s.lift);
        }
        auto& names = duration_names();
        auto name_of = [&](long long k) -> std::optional<std::string> {
            auto it = names.find(k);
            if (it == names.end()) return std::nullopt;
            return it->second;
        };
        if (n->is_grace) {
            n->type = name_of(d.kern);
        } else if (d.fraction.n > 0) {
            Fraction f = d.fraction * Fraction(division_);
            n->duration = std::max(1LL, f.n / f.d);
            n->type = name_of(d.kern == 0 ? 1 : d.kern);
        } else {
            n->duration = beats_;
            n->type = std::string("breve");
        }
        n->dots = d.dots;
        if (d.actual_notes != d.normal_notes) n->time_modification = std::make_pair(d.actual_notes, d.normal_notes);
        auto [slurs, beam] = split_slur_and_beam(s.slur);
        if (slurs == "slurStart") n->slurs = {"start"};
        else if (slurs == "slurStop") n->slurs = {"stop"};
        else if (slurs == "slurStart_slurStop") n->slurs = {"stop", "start"};
        n->confidence = s.confidence;
        if (s.image_coordinates)
            n->image_position = std::make_pair(pyround_int(s.image_coordinates->first), pyround_int(s.image_coordinates->second));
        return n;
    }
};

// ---------- passes.py ----------
void rebalance_voices(XPart& part) {
    for (auto& m : part.measures) {
        if (m.is_rest_filler) continue;
        std::vector<std::vector<std::shared_ptr<XNote>>> events;
        for (auto& n : m.notes()) {
            auto last = events.empty() ? nullptr : events.back()[0];
            if (n->is_chord && last && last->staff == n->staff && last->start == n->start && last->end() == n->end())
                events.back().push_back(n);
            else events.push_back({n});
        }
        std::vector<std::pair<int, std::vector<std::vector<std::shared_ptr<XNote>>>>> by_staff;
        for (auto& e : events) {
            bool found = false;
            for (auto& b : by_staff)
                if (b.first == e[0]->staff) {
                    b.second.push_back(e);
                    found = true;
                }
            if (!found) by_staff.push_back({e[0]->staff, {e}});
        }
        for (auto& [staff, evs] : by_staff) {
            std::vector<std::pair<long long, int>> active;
            auto sorted = evs;
            std::stable_sort(sorted.begin(), sorted.end(), [](auto& a, auto& b) {
                return std::make_pair(a[0]->start, a[0]->end()) < std::make_pair(b[0]->start, b[0]->end());
            });
            for (auto& e : sorted) {
                auto& f = e[0];
                std::vector<std::pair<long long, int>> keep;
                for (auto& a : active)
                    if (a.first > f->start) keep.push_back(a);
                active = keep;
                std::set<int> used;
                for (auto& a : active) used.insert(a.second);
                int v = f->is_second_voice() ? 2 : 1;
                if (used.count(v))
                    for (int c = 1; c <= (int)used.size() + 1; ++c)
                        if (!used.count(c)) {
                            v = c;
                            break;
                        }
                active.push_back({f->end(), v});
                for (auto& n : e) n->voice = xml_voice(staff, v - 1);
            }
        }
    }
}

void convert_ties(XPart& part) {
    std::map<std::pair<int, int>, std::vector<std::shared_ptr<XNote>>> previous;
    auto has = [](const std::vector<std::string>& v, const std::string& s) {
        return std::find(v.begin(), v.end(), s) != v.end();
    };
    auto remove_one = [](std::vector<std::string>& v, const std::string& s) {
        auto it = std::find(v.begin(), v.end(), s);
        if (it != v.end()) v.erase(it);
    };
    for (auto& m : part.measures)
        for (auto& ev : m.chords()) {
            auto key = std::make_pair(ev[0]->staff, ev[0]->voice);
            auto it = previous.find(key);
            std::vector<std::shared_ptr<XNote>> before;
            bool had = it != previous.end();
            if (had) before = it->second;
            previous[key] = ev;
            if (!had) continue;
            bool tied = false;
            for (auto& s : before) {
                if (!has(s->slurs, "start") || !s->pitch) continue;
                for (auto& e : ev) {
                    if (!e->pitch || e->pitch->key() != s->pitch->key()) continue;
                    if (!has(e->slurs, "stop")) continue;
                    remove_one(s->slurs, "start");
                    remove_one(e->slurs, "stop");
                    s->ties.insert(s->ties.begin(), "start");
                    e->ties.insert(e->ties.begin(), "stop");
                    tied = true;
                    break;
                }
            }
            if (tied && before.size() > 1 && ev.size() > 1) {
                std::map<std::string, std::shared_ptr<XNote>> by;
                for (auto& e : ev)
                    if (e->pitch) by[e->pitch->key()] = e;
                for (auto& s : before) {
                    if (!s->pitch) continue;
                    auto h = by.find(s->pitch->key());
                    if (h == by.end() || has(s->ties, "start") || has(h->second->ties, "stop")) continue;
                    s->ties.insert(s->ties.begin(), "start");
                    h->second->ties.insert(h->second->ties.begin(), "stop");
                }
            }
        }
}

void add_accidentals(XPart& part) {
    std::map<std::string, int> key_alters;
    for (auto& m : part.measures) {
        for (auto& i : m.items)
            if (auto k = std::get_if<XKey>(&i)) {
                key_alters.clear();
                std::string sharps = "FCGDAEB", flats = "BEADGCF";
                if (k->fifths > 0)
                    for (int q = 0; q < std::min(7, k->fifths); ++q) key_alters[std::string(1, sharps[q])] = 1;
                if (k->fifths < 0)
                    for (int q = 0; q < std::min(7, -k->fifths); ++q) key_alters[std::string(1, flats[q])] = -1;
            }
        bool new_line = false;
        for (auto& i : m.items)
            if (std::holds_alternative<XNewSystem>(i)) new_line = true;
        std::map<std::tuple<int, std::string, std::string>, int> active;
        std::set<std::tuple<long long, std::tuple<int, std::string, std::string>, int>> printed;
        auto notes = m.notes();
        std::stable_sort(notes.begin(), notes.end(), [](auto& a, auto& b) {
            return std::make_pair(a->start, !a->is_grace) < std::make_pair(b->start, !b->is_grace);
        });
        for (auto& n : notes) {
            bool stop = std::find(n->ties.begin(), n->ties.end(), "stop") != n->ties.end();
            if (!n->pitch || (stop && !(new_line && n->start == 0))) continue;
            auto pk = std::make_tuple(n->staff, n->pitch->step, n->pitch->octave);
            int alter = n->pitch->alter ? *n->pitch->alter : 0;
            int expected;
            auto a = active.find(pk);
            if (a != active.end()) expected = a->second;
            else {
                auto k = key_alters.find(n->pitch->step);
                expected = k == key_alters.end() ? 0 : k->second;
            }
            if (alter != expected) {
                auto unison = std::make_tuple(n->start, pk, alter);
                if (n->is_grace || !printed.count(unison)) {
                    static const std::map<int, std::string> acc{
                        {-1, "flat"}, {1, "sharp"}, {2, "double-sharp"}, {-2, "flat-flat"}, {0, "natural"}};
                    n->accidental = acc.at(alter);
                    if (!n->is_grace) printed.insert(unison);
                }
            }
            active[pk] = alter;
        }
    }
}

// ---------- writer.py ----------
std::string esc(const std::string& s) {
    std::string r;
    for (char c : s) {
        if (c == '&') r += "&amp;";
        else if (c == '<') r += "&lt;";
        else if (c == '>') r += "&gt;";
        else if (c == '"') r += "&quot;";
        else r += c;
    }
    return r;
}

class MeasureWriter {
public:
    std::ostringstream& out;
    long long cursor = 0;
    std::optional<std::pair<long long, bool>> header;
    explicit MeasureWriter(std::ostringstream& o) : out(o) {}

    void move_to(long long t) {
        if (t < cursor) out << "<backup><duration>" << cursor - t << "</duration></backup>";
        else if (t > cursor) out << "<forward><duration>" << t - cursor << "</duration></forward>";
        cursor = t;
    }

    void write(XMeasure& m) {
        for (auto& i : m.items)
            if (std::holds_alternative<XNewSystem>(i)) out << "<print new-system=\"yes\"/>";
        std::vector<std::shared_ptr<XBarline>> bars;
        for (auto& i : m.items)
            if (auto b = std::get_if<std::shared_ptr<XBarline>>(&i)) bars.push_back(*b);
        for (auto& b : bars)
            if (b->location == "left") barline(*b);
        // _voices
        auto notes = m.notes();
        std::stable_sort(notes.begin(), notes.end(), [](auto& a, auto& b) { return a->voice < b->voice; });
        std::vector<std::vector<Item>> voices;
        std::vector<int> voice_ids;
        for (auto& n : notes) {
            if (voice_ids.empty() || voice_ids.back() != n->voice) {
                voices.emplace_back();
                voice_ids.push_back(n->voice);
            }
            voices.back().push_back(n);
        }
        if (voices.empty()) voices.emplace_back();
        std::map<int, size_t> first_on_staff;
        for (size_t k = 0; k < voices.size(); ++k)
            for (auto& it : voices[k])
                if (auto n = std::get_if<std::shared_ptr<XNote>>(&it)) first_on_staff.emplace((*n)->staff, k);
        for (auto& i : m.items) {
            if (auto o = std::get_if<XOctaveShift>(&i)) {
                auto f = first_on_staff.find(o->staff);
                voices[f == first_on_staff.end() ? 0 : f->second].push_back(i);
            } else if (is_attribute(i)) {
                voices[0].push_back(i);
            }
        }
        for (auto& v : voices)
            std::stable_sort(v.begin(), v.end(), [](const Item& a, const Item& b) {
                auto ka = std::make_pair(item_time(a), std::holds_alternative<std::shared_ptr<XNote>>(a) ? 1 : 0);
                auto kb = std::make_pair(item_time(b), std::holds_alternative<std::shared_ptr<XNote>>(b) ? 1 : 0);
                return ka < kb;
            });
        for (auto& v : voices) {
            move_to(0);
            size_t k = 0;
            while (k < v.size()) {
                if (is_attribute(v[k])) {
                    size_t e = k;
                    long long t = item_time(v[k]);
                    while (e < v.size() && is_attribute(v[e]) && item_time(v[e]) == t) e++;
                    move_to(t);
                    attributes(std::vector<Item>(v.begin() + k, v.begin() + e));
                    header.reset();
                    k = e;
                    continue;
                }
                if (auto n = std::get_if<std::shared_ptr<XNote>>(&v[k])) {
                    if (!(*n)->is_chord) {
                        move_to((*n)->start);
                        cursor = (*n)->end();
                    }
                    note(**n);
                } else if (auto o = std::get_if<XOctaveShift>(&v[k])) {
                    move_to(o->time);
                    out << "<direction placement=\"" << o->placement << "\"><direction-type><octave-shift type=\""
                        << o->type << "\" size=\"8\" number=\"" << o->staff << "\"/></direction-type><staff>" << o->staff
                        << "</staff></direction>";
                }
                k++;
            }
        }
        std::vector<std::shared_ptr<XBarline>> right;
        for (auto& b : bars)
            if (b->location != "left") right.push_back(b);
        if (!right.empty()) move_to(std::max(cursor, m.end()));
        for (auto& b : right) barline(*b);
    }

    void note(const XNote& n) {
        out << "<note>";
        if (n.is_grace) out << "<grace/>";
        if (n.is_chord) out << "<chord/>";
        if (!n.pitch) out << (n.is_measure_rest ? "<rest measure=\"yes\"/>" : "<rest/>");
        else {
            out << "<pitch><step>" << n.pitch->step << "</step>";
            if (n.pitch->alter) out << "<alter>" << *n.pitch->alter << "</alter>";
            out << "<octave>" << n.pitch->octave << "</octave></pitch>";
        }
        if (n.duration) out << "<duration>" << *n.duration << "</duration>";
        for (auto& t : n.ties) out << "<tie type=\"" << t << "\"/>";
        out << "<voice>" << n.voice << "</voice>";
        if (n.type) out << "<type>" << *n.type << "</type>";
        for (int d = 0; d < n.dots; ++d) out << "<dot/>";
        if (n.accidental) out << "<accidental>" << *n.accidental << "</accidental>";
        if (n.time_modification)
            out << "<time-modification><actual-notes>" << n.time_modification->first << "</actual-notes><normal-notes>"
                << n.time_modification->second << "</normal-notes></time-modification>";
        out << "<staff>" << n.staff << "</staff>";
        if (!n.ties.empty() || !n.slurs.empty()) {
            out << "<notations>";
            for (auto& t : n.ties) out << "<tied type=\"" << t << "\"/>";
            for (auto& s : n.slurs) out << "<slur type=\"" << s << "\" number=\"" << n.staff << "\"/>";
            out << "</notations>";
        }
        if (n.confidence < 0.995) {
            char buf[32];
            std::snprintf(buf, sizeof buf, "%.3f", n.confidence);
            out << "<!-- conf: " << buf << " -->";
        }
        if (n.image_position) out << "<!-- imgpos: " << n.image_position->first << ", " << n.image_position->second << " -->";
        out << "</note>";
    }

    void attributes(const std::vector<Item>& items) {
        out << "<attributes>";
        if (header) out << "<divisions>" << header->first << "</divisions>";
        for (auto& i : items)
            if (auto k = std::get_if<XKey>(&i)) out << "<key><fifths>" << k->fifths << "</fifths></key>";
        for (auto& i : items)
            if (auto t = std::get_if<XTime>(&i))
                out << "<time><beats>" << t->beats << "</beats><beat-type>" << t->beat_type << "</beat-type></time>";
        if (header && header->second) out << "<staves>2</staves><part-symbol>brace</part-symbol>";
        std::vector<XClef> clefs;
        for (auto& i : items)
            if (auto c = std::get_if<XClef>(&i)) clefs.push_back(*c);
        std::stable_sort(clefs.begin(), clefs.end(), [](auto& a, auto& b) { return a.staff < b.staff; });
        for (auto& c : clefs) {
            out << "<clef number=\"" << c.staff << "\"><sign>" << c.sign << "</sign><line>" << c.line << "</line>";
            if (c.octave_change != 0) out << "<clef-octave-change>" << c.octave_change << "</clef-octave-change>";
            out << "</clef>";
        }
        for (auto& i : items)
            if (auto d = std::get_if<XStaffDetails>(&i))
                out << "<staff-details number=\"" << d->staff << "\" print-object=\"" << (d->print_object ? "yes" : "no")
                    << "\"/>";
        for (auto& i : items)
            if (auto r = std::get_if<XMultipleRest>(&i))
                out << "<measure-style><multiple-rest>" << r->measures << "</multiple-rest></measure-style>";
        out << "</attributes>";
    }

    void barline(const XBarline& b) {
        out << "<barline location=\"" << b.location << "\">";
        if (b.style) out << "<bar-style>" << *b.style << "</bar-style>";
        if (b.ending) out << "<ending type=\"" << b.ending->first << "\" number=\"" << b.ending->second << "\"/>";
        if (b.repeat) out << "<repeat direction=\"" << *b.repeat << "\"/>";
        out << "</barline>";
    }
};

}  // namespace

std::string generate_music_xml(const std::vector<std::vector<EncodedSymbol>>& staffs, const std::string& title) {
    std::vector<XPart> parts;
    for (size_t i = 0; i < staffs.size(); ++i) {
        bool lower = false;
        for (auto& s : staffs[i]) lower = lower || is_lower_position(s.position);
        parts.push_back(XPart{"P" + std::to_string(i + 1), lower, {}, 0});
    }
    for (size_t i = 0; i < parts.size(); ++i) {
        PartBuilder(staffs[i], parts[i]).build();
        rebalance_voices(parts[i]);
        convert_ties(parts[i]);
        add_accidentals(parts[i]);
    }
    // shorten_measure_rests_in_pickup
    bool ok = true;
    for (auto& p : parts) ok = ok && !p.measures.empty() && p.divisions > 0;
    if (ok) {
        std::vector<Fraction> played;
        for (auto& p : parts) {
            bool any = false;
            for (auto& n : p.measures[0].notes()) any = any || !n->is_rest();
            if (any) played.push_back(Fraction(p.measures[0].end(), p.divisions));
        }
        if (!played.empty()) {
            Fraction pickup = *std::max_element(played.begin(), played.end());
            for (auto& p : parts) {
                auto& m = p.measures[0];
                Fraction f = pickup * Fraction(p.divisions);
                long long duration = std::max(1LL, f.n / f.d);
                auto notes = m.notes();
                if (notes.empty()) {
                    for (int staff : {1, 2}) {
                        if (staff == 2 && !p.has_two_staves) continue;
                        auto n = std::make_shared<XNote>();
                        n->staff = staff;
                        n->voice = staff == 1 ? 1 : 5;
                        n->is_measure_rest = true;
                        n->duration = duration;
                        m.items.push_back(n);
                    }
                    continue;
                }
                bool only = true;
                for (auto& n : notes) only = only && n->is_measure_rest;
                if (only && Fraction(m.end(), p.divisions) > pickup)
                    for (auto& n : notes) n->duration = duration;
            }
        }
    }
    std::ostringstream out;
    out << "<?xml version='1.0' encoding='UTF-8'?>\n<score-partwise version=\"4.0\"><work><work-title>" << esc(title)
        << "</work-title></work><identification><encoding><software>homr</software></encoding></identification><defaults/>";
    out << "<part-list>";
    for (size_t i = 0; i < parts.size(); ++i) {
        auto& p = parts[i];
        std::string name = p.has_two_staves ? "Piano" : "Voice";
        out << "<score-part id=\"" << p.id << "\"><part-name>" << name << "</part-name><score-instrument id=\"" << p.id
            << "-I1\"><instrument-name>" << name << "</instrument-name><instrument-sound>"
            << (p.has_two_staves ? "keyboard.piano" : "voice") << "</instrument-sound></score-instrument><midi-instrument id=\""
            << p.id << "-I1\"><midi-channel>" << i + 1 << "</midi-channel><midi-program>" << (p.has_two_staves ? 1 : 54)
            << "</midi-program><volume>100</volume><pan>0</pan></midi-instrument></score-part>";
    }
    out << "</part-list>";
    for (auto& p : parts) {
        out << "<part id=\"" << p.id << "\">";
        for (size_t k = 0; k < p.measures.size(); ++k) {
            out << "<measure number=\"" << p.measures[k].number << "\">";
            MeasureWriter w(out);
            if (k == 0) w.header = std::make_pair(p.divisions, p.has_two_staves);
            w.write(p.measures[k]);
            out << "</measure>";
        }
        out << "</part>";
    }
    out << "</score-partwise>";
    return out.str();
}

}  // namespace homr
