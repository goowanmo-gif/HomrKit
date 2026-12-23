// Moves the image position of each recognized note onto its notehead. Not part of homr:
// the decoder's attention only points near a note, often at its stem or a neighbouring space.
// Licensed under AGPL-3.0 with the homr app permission (see LICENSE and LICENSE_EXCEPTION.md).
#include <cmath>
#include <map>

#include "homr/tromr.hpp"

namespace homr {

namespace {

constexpr int LINES = constants::number_of_lines_on_a_staff;

// The five lines of the upper or lower staff at x: bottom line and line distance
struct Lines {
    double bottom, unit;
    double y_of(double step) const { return bottom - step * unit / 2; }
    double step_of(double y) const { return (bottom - y) * 2 / unit; }
};

std::optional<Lines> lines_at(const Staff& staff, double x, bool lower) {
    // get_at gives up far from the grid, and the first or last note can be there
    const StaffPoint* p = staff.get_at(std::clamp(x, staff.min_x, staff.max_x));
    if (!p) return std::nullopt;
    const size_t first = lower ? LINES : 0;
    if (p->y.size() < first + LINES) return std::nullopt;
    const double top = p->y[first], bottom = p->y[first + LINES - 1];
    if (bottom - top < 1) return std::nullopt;
    return Lines{bottom, (bottom - top) / (LINES - 1)};
}

int diatonic(char letter, int octave) {
    static const std::string letters = "CDEFGAB";
    return octave * 7 + static_cast<int>(letters.find(letter));
}

// Diatonic number of the bottom line for a clef like "clef_G2"
std::optional<int> bottom_line_of(const std::string& clef) {
    if (clef.size() < 7 || !isdigit(static_cast<unsigned char>(clef[6]))) return std::nullopt;
    const int line = clef[6] - '0';
    switch (clef[5]) {
        case 'G': return diatonic('G', 4) - 2 * (line - 1);
        case 'F': return diatonic('F', 3) - 2 * (line - 1);
        case 'C': return diatonic('C', 4) - 2 * (line - 1);
        default: return std::nullopt;
    }
}

struct Target {
    size_t symbol;
    size_t chord;  // symbols with the same number sound together
    int step;      // 0 = bottom line
    double x;      // from the attention
    std::optional<Point2> head;
};

struct Head {
    Point2 center;
    double step;
    bool used = false;
};

// Pairs the notes on one line or space with the heads found there, both from left to right.
// Notes on the same line can't swap places, so repeated notes stay in order.
void align(std::vector<Target*>& notes, std::vector<Head*>& heads, double max_distance) {
    const size_t n = notes.size(), m = heads.size();
    if (n == 0 || m == 0) return;
    // An unpaired note costs as much as the farthest allowed pair
    std::vector<std::vector<double>> cost(n + 1, std::vector<double>(m + 1, 0));
    for (size_t i = 1; i <= n; ++i) cost[i][0] = i * max_distance;
    auto distance = [&](size_t i, size_t j) { return std::abs(notes[i]->x - heads[j]->center.first); };
    for (size_t i = 1; i <= n; ++i)
        for (size_t j = 1; j <= m; ++j) {
            cost[i][j] = std::min(cost[i - 1][j] + max_distance, cost[i][j - 1]);
            const double d = distance(i - 1, j - 1);
            if (d <= max_distance) cost[i][j] = std::min(cost[i][j], cost[i - 1][j - 1] + d);
        }
    for (size_t i = n, j = m; i > 0 && j > 0;) {
        if (cost[i][j] == cost[i][j - 1]) {
            --j;
        } else if (cost[i][j] == cost[i - 1][j] + max_distance) {
            --i;
        } else {
            --i;
            --j;
            notes[i]->head = heads[j]->center;
            heads[j]->used = true;
        }
    }
}

void place_on_staff(const Staff& staff, bool lower, std::vector<Target>& targets) {
    std::vector<Head> heads;
    for (auto& note : staff.get_notes()) {
        auto lines = lines_at(staff, note->center.first, lower);
        if (lines) heads.push_back({note->center, lines->step_of(note->center.second)});
    }
    std::stable_sort(heads.begin(), heads.end(), [](auto& a, auto& b) { return a.center.first < b.center.first; });

    std::map<int, std::vector<Target*>> by_step;
    for (auto& t : targets) by_step[t.step].push_back(&t);
    const double reach = 3.5 * staff.average_unit_size;
    // First the heads right on the line or space, then the ones detected a little off
    for (double tolerance : {0.5, 1.0}) {
        for (auto& [step, all] : by_step) {
            std::vector<Target*> notes;
            for (auto* t : all)
                if (!t->head) notes.push_back(t);
            std::vector<Head*> near;
            for (auto& h : heads)
                if (!h.used && std::abs(h.step - step) <= tolerance) near.push_back(&h);
            align(notes, near, reach);
        }
    }
}

}  // namespace

void move_to_noteheads(std::vector<EncodedSymbol>& symbols, const Staff& staff) {
    std::vector<Target> targets[2];  // upper, lower
    int bottom_line[2] = {diatonic('E', 4), diatonic('G', 2)};
    size_t chord = 0;
    bool joined = false;
    for (size_t i = 0; i < symbols.size(); ++i) {
        const auto& s = symbols[i];
        if (s.rhythm == "chord") {
            joined = true;
            continue;
        }
        if (!joined) ++chord;
        joined = false;
        const int hand = staff.is_grandstaff && is_lower_position(s.position) ? 1 : 0;
        if (starts_with(s.rhythm, "clef")) {
            if (auto line = bottom_line_of(s.rhythm)) bottom_line[hand] = *line;
            continue;
        }
        if (!starts_with(s.rhythm, "note") || !s.coordinates || std::isnan(s.coordinates->first)) continue;
        if (s.pitch.size() != 2 || s.pitch[0] < 'A' || s.pitch[0] > 'G' || !isdigit(static_cast<unsigned char>(s.pitch[1])))
            continue;
        const int step = diatonic(s.pitch[0], s.pitch[1] - '0') - bottom_line[hand];
        targets[hand].push_back({i, chord, step, s.coordinates->first, std::nullopt});
    }
    for (int hand = 0; hand < 2; ++hand) {
        place_on_staff(staff, hand == 1, targets[hand]);
        for (auto& t : targets[hand]) {
            auto& at = *symbols[t.symbol].coordinates;
            if (t.head) {
                at = *t.head;
                continue;
            }
            // No head found: take x from the rest of the chord, and y from the pitch
            for (auto& other : targets[hand])
                if (other.chord == t.chord && other.head) {
                    at.first = other.head->first;
                    break;
                }
            if (auto lines = lines_at(staff, at.first, hand == 1)) at.second = lines->y_of(t.step);
        }
    }
}

}  // namespace homr
