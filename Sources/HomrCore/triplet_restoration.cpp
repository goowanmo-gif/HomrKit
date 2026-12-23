// Port of homr/triplet_restoration.py: restores triplets printed without their "3".
#include <map>
#include <regex>
#include <set>

#include "homr/vocabulary.hpp"

namespace homr {
namespace {

struct TNote {
    std::string voice;
    Fraction duration;
    int index;
};
using TMeasure = std::vector<std::vector<TNote>>;
using IndexSet = std::set<int>;

const std::regex& plain_re() {
    static const std::regex r("^(note|rest)_(4|8|16|32|64)$");
    return r;
}

EncodedSymbol as_triplet(const EncodedSymbol& s) {
    std::smatch m;
    if (!std::regex_match(s.rhythm, m, plain_re())) return s;
    auto r = s;
    r.rhythm = m[1].str() + "_" + std::to_string(std::stoi(m[2]) * 3 / 2);
    return r;
}

bool is_note_or_rest(const std::string& r) { return starts_with(r, "note") || starts_with(r, "rest"); }

std::vector<TMeasure> split_into_measures(const std::vector<EncodedSymbol>& symbols) {
    // sort_token_chords, but on indices
    std::vector<std::vector<int>> chords;
    bool in_chord = false;
    for (int i = 0; i < (int)symbols.size(); ++i) {
        if (symbols[i].rhythm == "chord") in_chord = true;
        else if (in_chord && !chords.empty()) {
            chords.back().push_back(i);
            in_chord = false;
        } else {
            chords.push_back({i});
        }
    }
    for (auto& c : chords)
        std::stable_sort(c.begin(), c.end(), [&](int a, int b) { return symbols[a] < symbols[b]; });
    std::vector<TMeasure> ms(1);
    for (auto& c : chords) {
        const auto& r = symbols[c[0]].rhythm;
        if (contains(r, "barline") || contains(r, "repeat")) ms.emplace_back();
        else if (is_note_or_rest(r) && !(r.size() && r.back() == 'm')) {
            std::vector<TNote> notes;
            for (int i : c)
                if (is_note_or_rest(symbols[i].rhythm))
                    notes.push_back(TNote{symbols[i].position, symbols[i].get_duration().fraction, i});
            ms.back().push_back(notes);
        }
    }
    return ms;
}

struct Played {
    Fraction start;
    std::vector<std::pair<std::string, Fraction>> notes;
};

std::vector<Played> play(const TMeasure& m, const IndexSet& triplets = {}) {
    std::vector<Played> out;
    Fraction clock(0);
    std::vector<Fraction> sounding;
    for (auto& chord : m) {
        Played p{clock, {}};
        for (auto& n : chord) {
            Fraction played = triplets.count(n.index) ? n.duration * Fraction(2) / Fraction(3) : n.duration;
            if (played > Fraction(0)) p.notes.emplace_back(n.voice, clock + played);
        }
        out.push_back(p);
        if (!p.notes.empty()) {
            for (auto& [v, e] : p.notes) sounding.push_back(e);
            std::optional<Fraction> mn;
            for (auto& e : sounding)
                if (e > clock && (!mn || e < *mn)) mn = e;
            clock = *mn;
            std::vector<Fraction> keep;
            for (auto& e : sounding)
                if (e > clock) keep.push_back(e);
            sounding = keep;
        }
    }
    return out;
}

struct Breaks {
    int count;
    Fraction size;
    bool operator<(const Breaks& o) const {
        if (count != o.count) return count < o.count;
        return size < o.size;
    }
    bool operator==(const Breaks& o) const { return count == o.count && size == o.size; }
};

Fraction absf(const Fraction& f) { return f < Fraction(0) ? Fraction(0) - f : f; }

Breaks count_breaks(const TMeasure& m, const IndexSet& triplets = {}) {
    std::vector<std::pair<std::string, Fraction>> end_of_voice;  // insertion ordered dict
    auto find = [&](const std::string& v) -> Fraction* {
        for (auto& e : end_of_voice)
            if (e.first == v) return &e.second;
        return nullptr;
    };
    Breaks b{0, Fraction(0)};
    for (auto& p : play(m, triplets)) {
        std::vector<std::pair<std::string, Fraction>> ends;
        for (auto& [v, e] : p.notes) {
            bool found = false;
            for (auto& x : ends)
                if (x.first == v) {
                    x.second = std::max(x.second, e);
                    found = true;
                }
            if (!found) ends.emplace_back(v, e);
        }
        for (auto& [v, e] : ends) {
            auto prev = find(v);
            if (prev && *prev != p.start) {
                b.count++;
                b.size = b.size + absf(p.start - *prev);
            }
        }
        for (auto& [v, e] : ends) {
            auto prev = find(v);
            if (prev) *prev = e;
            else end_of_voice.emplace_back(v, e);
        }
    }
    if (!end_of_voice.empty()) {
        Fraction mx = end_of_voice[0].second;
        for (auto& e : end_of_voice) mx = std::max(mx, e.second);
        for (auto& e : end_of_voice)
            if (e.second != mx) {
                b.count++;
                b.size = b.size + (mx - e.second);
            }
    }
    return b;
}

Fraction get_length(const TMeasure& m) {
    Fraction mx(0);
    for (auto& p : play(m))
        for (auto& [v, e] : p.notes) mx = std::max(mx, e);
    return mx;
}

struct Three {
    std::vector<int> places;
    std::string value;
    IndexSet indices;
    bool off_beat;
};

std::vector<Three> find_single_threes(const TMeasure& m, const std::vector<EncodedSymbol>& symbols) {
    std::vector<Three> found;
    std::set<std::string> voices;
    for (auto& c : m)
        for (auto& n : c) voices.insert(n.voice);
    for (auto& voice : voices) {
        std::vector<std::pair<int, std::vector<int>>> chords;
        for (int place = 0; place < (int)m.size(); ++place) {
            std::vector<int> notes;
            for (auto& n : m[place])
                if (n.voice == voice) notes.push_back(n.index);
            if (!notes.empty()) chords.emplace_back(place, notes);
        }
        std::vector<std::optional<std::string>> values;
        for (auto& [place, notes] : chords) {
            bool all = true;
            std::set<std::string> plain;
            for (int idx : notes) {
                std::smatch mm;
                if (std::regex_match(symbols[idx].rhythm, mm, plain_re())) plain.insert(mm[2]);
                else all = false;
            }
            if (all && plain.size() == 1) values.push_back(*plain.begin());
            else values.push_back(std::nullopt);
        }
        int start_of_run = 0;
        for (int i = 0; i < (int)values.size(); ++i) {
            auto& value = values[i];
            if (i > 0 && (!value || value != values[i - 1])) start_of_run = i;
            if (!value) continue;
            if (i + 3 > (int)values.size()) continue;
            bool three = values[i + 1] == value && values[i + 2] == value;
            if (!three) continue;
            std::vector<int> in_voice;
            std::vector<int> places;
            for (int k = i; k < i + 3; ++k) {
                places.push_back(chords[k].first);
                in_voice.insert(in_voice.end(), chords[k].second.begin(), chords[k].second.end());
            }
            bool any_note = false;
            for (int idx : in_voice) any_note = any_note || starts_with(symbols[idx].rhythm, "note");
            if (!any_note) continue;
            Three* existing = nullptr;
            for (auto& f : found)
                if (f.places == places && f.value == *value) existing = &f;
            if (!existing) {
                found.push_back(Three{places, *value, {}, false});
                existing = &found.back();
            }
            existing->indices.insert(in_voice.begin(), in_voice.end());
            existing->off_beat = existing->off_beat || (i - start_of_run) % 3 != 0;
        }
    }
    return found;
}

std::vector<Three> add_following_three(const std::vector<Three>& in_a_row, const std::vector<Three>& single,
                                       const TMeasure& m, const std::vector<EncodedSymbol>& symbols) {
    std::vector<Three> longer;
    for (auto& t : in_a_row) {
        std::set<std::string> voices;
        for (int idx : t.indices) voices.insert(symbols[idx].position);
        std::optional<int> next_place;
        for (int place = t.places.back() + 1; place < (int)m.size() && !next_place; ++place)
            for (auto& n : m[place])
                if (voices.count(n.voice)) {
                    next_place = place;
                    break;
                }
        for (auto& s : single) {
            if (s.value != t.value || !next_place || s.places[0] != *next_place) continue;
            bool disjoint = true;
            for (int idx : s.indices)
                if (t.indices.count(idx)) disjoint = false;
            if (!disjoint) continue;
            std::set<std::string> nv;
            for (int idx : s.indices) nv.insert(symbols[idx].position);
            if (nv != voices) continue;
            std::vector<int> places = t.places;
            places.insert(places.end(), s.places.begin(), s.places.end());
            IndexSet idx = t.indices;
            idx.insert(s.indices.begin(), s.indices.end());
            bool replaced = false;
            for (auto& l : longer)
                if (l.places == places && l.value == t.value) {
                    l.indices = idx;
                    l.off_beat = t.off_beat;
                    replaced = true;
                }
            if (!replaced) longer.push_back(Three{places, t.value, idx, t.off_beat});
        }
    }
    return longer;
}

std::vector<std::pair<IndexSet, bool>> find_threes(const TMeasure& m, const std::vector<EncodedSymbol>& symbols) {
    auto single = find_single_threes(m, symbols);
    std::vector<std::pair<IndexSet, bool>> threes;
    auto set_default = [&](const IndexSet& s, bool ob, bool overwrite) {
        for (auto& t : threes)
            if (t.first == s) {
                if (overwrite) t.second = ob;
                return;
            }
        threes.emplace_back(s, ob);
    };
    for (auto& s : single) set_default(s.indices, s.off_beat, true);  // dict(): later wins
    auto in_a_row = single;
    for (int k = 0; k < 4 - 1; ++k) {
        in_a_row = add_following_three(in_a_row, single, m, symbols);
        for (auto& t : in_a_row) set_default(t.indices, t.off_beat, false);
    }
    std::stable_sort(threes.begin(), threes.end(), [](auto& a, auto& b) {
        return std::lexicographical_compare(a.first.begin(), a.first.end(), b.first.begin(), b.first.end());
    });
    return threes;
}

std::vector<IndexSet> choose_triplets(const TMeasure& m, const std::vector<EncodedSymbol>& symbols) {
    std::vector<IndexSet> chosen;
    IndexSet triplets;
    Breaks breaks = count_breaks(m);
    if (breaks.count == 0 || get_length(m) > Fraction(2)) return {};
    auto threes = find_threes(m, symbols);
    while (true) {
        bool have = false;
        Breaks best_b{0, Fraction(0)};
        bool best_ob = false;
        IndexSet best;
        for (auto& [idx, ob] : threes) {
            bool disjoint = true;
            for (int i : idx)
                if (triplets.count(i)) disjoint = false;
            if (!disjoint) continue;
            IndexSet u = triplets;
            u.insert(idx.begin(), idx.end());
            Breaks b = count_breaks(m, u);
            bool better = !have || b < best_b ||
                          (b == best_b && (ob < best_ob || (ob == best_ob && std::lexicographical_compare(
                                                                                 idx.begin(), idx.end(),
                                                                                 best.begin(), best.end()))));
            if (better) {
                have = true;
                best_b = b;
                best_ob = ob;
                best = idx;
            }
        }
        if (!have) break;
        if (best_b.count >= breaks.count) break;
        chosen.push_back(best);
        triplets.insert(best.begin(), best.end());
        breaks = best_b;
    }
    return chosen;
}

std::string note_value(const std::vector<EncodedSymbol>& symbols, const IndexSet& idx) {
    auto parts = split(symbols[*idx.begin()].rhythm, '_');
    return parts.size() > 1 ? parts[1] : "";
}

}  // namespace

std::vector<EncodedSymbol> restore_unmarked_triplets(const std::vector<EncodedSymbol>& symbols) {
    auto measures = split_into_measures(symbols);
    std::vector<std::vector<IndexSet>> chosen;
    for (auto& m : measures) chosen.push_back(choose_triplets(m, symbols));
    std::map<std::string, int> shown;
    for (auto& in_m : chosen)
        for (auto& idx : in_m) shown[note_value(symbols, idx)]++;
    std::set<int> trip;
    for (auto& in_m : chosen)
        for (auto& idx : in_m)
            if (shown[note_value(symbols, idx)] >= 3) trip.insert(idx.begin(), idx.end());
    std::vector<EncodedSymbol> out;
    for (int i = 0; i < (int)symbols.size(); ++i) out.push_back(trip.count(i) ? as_triplet(symbols[i]) : symbols[i]);
    return out;
}

}  // namespace homr
