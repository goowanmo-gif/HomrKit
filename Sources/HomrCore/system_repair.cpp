// Port of homr/system_repair.py
#include "homr/system_repair.hpp"

#include <limits>
#include <map>
#include <set>

namespace homr {
namespace {

using Layout = std::vector<bool>;

// Counter that remembers insertion order
struct Counter {
    std::vector<std::pair<Layout, int>> items;
    void add(const Layout& l) {
        for (auto& it : items)
            if (it.first == l) {
                it.second++;
                return;
            }
        items.emplace_back(l, 1);
    }
    int get(const Layout& l) const {
        for (auto& it : items)
            if (it.first == l) return it.second;
        return 0;
    }
};

std::vector<StaffPtr> flatten(const std::vector<MultiStaff>& s) {
    std::vector<StaffPtr> r;
    for (auto& m : s) r.insert(r.end(), m.staffs.begin(), m.staffs.end());
    return r;
}

Layout layout_of(const MultiStaff& row) {
    Layout l;
    for (auto& s : row.staffs) l.push_back(s->is_grandstaff);
    return l;
}

bool is_uniform(const std::vector<MultiStaff>& s) {
    std::set<Layout> ls;
    for (auto& r : s) ls.insert(layout_of(r));
    return ls.size() == 1;
}

std::optional<Layout> most_common(const Counter& c) {
    if (c.items.empty()) return std::nullopt;
    // most_common: stable sort by count descending
    auto items = c.items;
    std::stable_sort(items.begin(), items.end(), [](auto& a, auto& b) { return a.second > b.second; });
    if (items.size() > 1 && items[1].second == items[0].second) return std::nullopt;
    return items[0].first;
}

std::optional<double> vertical_gap(const Staff& upper, const Staff& lower) {
    std::map<long, const StaffPoint*> up;
    for (auto& p : upper.grid) up[pyround_int(p.x)] = &p;
    std::vector<double> gaps;
    for (auto& p : lower.grid) {
        auto it = up.find(pyround_int(p.x));
        if (it != up.end()) gaps.push_back(p.y[0] - it->second->y.back());
    }
    if (gaps.empty()) return std::nullopt;
    return median(gaps);
}

using Pairs = std::set<std::pair<const Staff*, const Staff*>>;

Pairs possible_grandstaffs(const std::vector<MultiStaff>& staffs, bool strict, bool guess_lone) {
    auto flat = flatten(staffs);
    std::map<const Staff*, int> system_of;
    for (size_t i = 0; i < staffs.size(); ++i)
        for (auto& s : staffs[i].staffs) system_of[s.get()] = (int)i;
    const int lines = constants::number_of_lines_on_a_staff;
    std::vector<double> gg;
    for (auto& s : flat)
        if (s->is_grandstaff)
            for (auto& p : s->grid)
                if ((int)p.y.size() == 2 * lines)
                    gg.push_back((p.y[lines] - p.y[lines - 1]) * (lines - 1) / (p.y[lines - 1] - p.y[0]));
    double max_gap = gg.empty() ? std::numeric_limits<double>::infinity() : 1.5 * median(gg);
    std::vector<std::optional<double>> measured;
    std::vector<double> gaps;
    for (size_t i = 0; i + 1 < flat.size(); ++i) {
        auto g = vertical_gap(*flat[i], *flat[i + 1]);
        measured.push_back(g);
        gaps.push_back(g ? *g : flat[i + 1]->min_y - flat[i]->max_y);
    }
    Pairs result;
    for (size_t i = 0; i + 1 < flat.size(); ++i) {
        auto& upper = flat[i];
        auto& lower = flat[i + 1];
        auto gap = measured[i];
        double unit = std::min(upper->average_unit_size, lower->average_unit_size);
        if (upper->is_grandstaff || lower->is_grandstaff || !gap || *gap > max_gap * unit) continue;
        std::vector<double> neighbors;
        for (long j : {(long)i - 1, (long)i + 1})
            if (0 <= j && j < (long)gaps.size() && !flat[j]->is_grandstaff && !flat[j + 1]->is_grandstaff)
                neighbors.push_back(gaps[j]);
        bool connected = system_of[upper.get()] == system_of[lower.get()];
        bool lone = staffs[system_of[upper.get()]].staffs.size() == 1 && staffs[system_of[lower.get()]].staffs.size() == 1;
        bool guess = !strict && (guess_lone || !lone);
        bool all_closer = true;
        for (double n : neighbors)
            if (!(*gap < 0.8 * n)) all_closer = false;
        if (guess || connected || all_closer) result.insert({upper.get(), lower.get()});
    }
    return result;
}

std::optional<std::vector<StaffPtr>> fit_to_layout(const std::vector<StaffPtr>& staffs, const Layout& layout,
                                                   const Pairs& gs) {
    std::vector<StaffPtr> result;
    size_t i = 0;
    for (bool g : layout) {
        if (i < staffs.size() && staffs[i]->is_grandstaff == g) {
            result.push_back(staffs[i]);
            i++;
        } else if (g && i + 1 < staffs.size() && !staffs[i]->is_grandstaff && !staffs[i + 1]->is_grandstaff &&
                   gs.count({staffs[i].get(), staffs[i + 1].get()})) {
            result.push_back(staffs[i]->merge(*staffs[i + 1]));
            i += 2;
        } else {
            return std::nullopt;
        }
    }
    if (i == staffs.size()) return result;
    return std::nullopt;
}

bool any_of(const Layout& l) {
    for (bool b : l)
        if (b) return true;
    return false;
}

std::optional<std::pair<std::vector<StaffPtr>, size_t>> fit_neighbors(const std::vector<MultiStaff>& staffs, size_t start,
                                                                       const Layout& layout, const Pairs& gs) {
    for (size_t end = start + 1; end <= staffs.size(); ++end) {
        std::vector<MultiStaff> sub(staffs.begin() + start, staffs.begin() + end);
        auto group = flatten(sub);
        if (group.size() > 2 * layout.size()) return std::nullopt;
        if (!any_of(layout) && group.size() == end - start && end - start > 1) continue;
        auto f = fit_to_layout(group, layout, gs);
        if (f) return std::make_pair(*f, end);
    }
    return std::nullopt;
}

Layout repeat(const Layout& l, size_t n) {
    Layout r;
    for (size_t k = 0; k < n; ++k) r.insert(r.end(), l.begin(), l.end());
    return r;
}

std::vector<MultiStaff> repair(const std::vector<MultiStaff>& staffs, const Layout& layout, bool strict = false,
                               bool guess_lone = true) {
    auto gs = possible_grandstaffs(staffs, strict, guess_lone);
    std::vector<MultiStaff> result;
    size_t i = 0;
    while (i < staffs.size()) {
        if (layout_of(staffs[i]) == layout) {
            result.push_back(staffs[i]);
            i++;
            continue;
        }
        auto& row = staffs[i].staffs;
        size_t repeats = row.size() / layout.size();
        if (repeats > 1 && layout_of(staffs[i]) == repeat(layout, repeats) && !staffs[i].certain) {
            for (size_t k = 0; k < row.size(); k += layout.size()) {
                std::vector<StaffPtr> part(row.begin() + k, row.begin() + std::min(row.size(), k + layout.size()));
                result.emplace_back(part, std::vector<RotatedBoundingBox>{});
            }
            i++;
            continue;
        }
        auto fit = fit_neighbors(staffs, i, layout, gs);
        if (!fit) {
            result.push_back(staffs[i]);
            i++;
        } else {
            result.emplace_back(fit->first, std::vector<RotatedBoundingBox>{});
            i = fit->second;
        }
    }
    return result;
}

double repair_score(const std::vector<MultiStaff>& staffs, const Layout& layout) {
    std::map<const Staff*, const MultiStaff*> system_of;
    for (auto& row : staffs)
        for (auto& s : row.staffs) system_of[s.get()] = &row;
    double score = 0;
    int sum_layout = 0;
    for (bool b : layout) sum_layout += b;
    for (auto& row : repair(staffs, layout, true)) {
        if (layout_of(row) != layout) continue;
        std::set<const Staff*> ids;
        for (auto& s : row.staffs) ids.insert(s.get());
        bool contradicts = false;
        for (auto& s : row.staffs) {
            auto it = system_of.find(s.get());
            if (it == system_of.end()) {
                contradicts = true;
                continue;
            }
            for (auto& o : it->second->staffs)
                if (!ids.count(o.get())) contradicts = true;
        }
        score += (row.staffs.size() + sum_layout) * (contradicts ? 0.5 : 1);
    }
    return score;
}

Counter mixed_layouts(const std::vector<MultiStaff>& staffs) {
    Counter mixed;
    for (auto& row : staffs) {
        auto l = layout_of(row);
        std::set<bool> u(l.begin(), l.end());
        if (u.size() > 1) mixed.add(l);
    }
    for (size_t i = 0; i + 1 < staffs.size(); ++i) {
        auto pair = layout_of(staffs[i]);
        auto lo = layout_of(staffs[i + 1]);
        pair.insert(pair.end(), lo.begin(), lo.end());
        if (pair == Layout{false, true} || pair == Layout{true, false}) mixed.add(pair);
    }
    return mixed;
}

bool is_shown_by_mixed(const std::vector<MultiStaff>& staffs, const Layout& layout) {
    auto m = mixed_layouts(staffs);
    auto mc = most_common(m);
    return mc && *mc == layout && m.get(layout) > 1;
}

std::optional<Layout> common_layout(const std::vector<MultiStaff>& staffs) {
    auto mixed = mixed_layouts(staffs);
    auto l = most_common(mixed);
    if (l && mixed.get(*l) > 1) return l;
    Counter counts;
    for (auto& row : staffs) counts.add(layout_of(row));
    std::set<Layout> all;
    for (auto& it : counts.items) all.insert(it.first);
    for (auto& it : mixed.items) all.insert(it.first);
    std::vector<Layout> cands;
    for (auto& c : all) {
        bool all_g = true;
        for (bool b : c) all_g = all_g && b;
        if (!(c.size() > 1 && all_g && counts.get(c) < 2)) cands.push_back(c);
    }
    if (cands.empty()) return std::nullopt;
    std::optional<Layout> best;
    std::pair<double, int> best_key;
    for (auto& c : cands) {
        std::pair<double, int> key{repair_score(staffs, c), counts.get(c)};
        if (!best || key > best_key) {
            best = c;
            best_key = key;
        }
    }
    return best;
}

std::vector<MultiStaff> drop_single_at_end(const std::vector<MultiStaff>& staffs, const Layout& layout) {
    std::vector<const MultiStaff*> single;
    for (auto& row : staffs)
        if (layout_of(row) == Layout{false}) single.push_back(&row);
    bool only_g = std::find(layout.begin(), layout.end(), false) == layout.end();
    if (!only_g || staffs.size() < 3 || single.size() != 1 || single[0] != &staffs.back()) return staffs;
    log("Removing a single staff below the last system, it doesn't fit the layout");
    return std::vector<MultiStaff>(staffs.begin(), staffs.end() - 1);
}

std::optional<std::tuple<int, int, int>> find_periodic_core(const std::vector<StaffPtr>& flat) {
    Layout layout;
    for (auto& s : flat) layout.push_back(s->is_grandstaff);
    int n = (int)layout.size();
    std::optional<std::tuple<int, int, int, int>> best;
    for (int period = 1; period <= n / 2; ++period)
        for (int ft = 0; ft <= period; ++ft)
            for (int bt = 0; bt <= period; ++bt) {
                if (n - bt < ft) continue;
                Layout core(layout.begin() + ft, layout.begin() + std::max(ft, n - bt));
                if ((int)core.size() < 2 * period || core.size() % period != 0) continue;
                bool same = true;
                for (size_t i = 0; i < core.size(); i += period)
                    if (!std::equal(core.begin() + i, core.begin() + i + period, core.begin())) same = false;
                if (!same) continue;
                std::tuple<int, int, int, int> cand{ft + bt, period, ft, bt};
                if (!best || std::make_pair(ft + bt, period) < std::make_pair(std::get<0>(*best), std::get<1>(*best)))
                    best = cand;
            }
    if (!best) return std::nullopt;
    return std::make_tuple(std::get<1>(*best), std::get<2>(*best), std::get<3>(*best));
}

std::optional<std::vector<MultiStaff>> regroup_by_pattern(const std::vector<MultiStaff>& staffs) {
    auto flat = flatten(staffs);
    auto core = find_periodic_core(flat);
    if (!core) return std::nullopt;
    auto [period, ft, bt] = *core;
    int end = (int)flat.size() - bt;
    std::set<bool> pattern;
    for (int k = ft; k < ft + period; ++k) pattern.insert(flat[k]->is_grandstaff);
    bool mixes = pattern.size() == 2;
    bool trimmed = ft > 0 || bt > 0;
    bool nothing = true;
    for (auto& r : staffs)
        if (r.staffs.size() != 1) nothing = false;
    if (!mixes || (trimmed && !nothing)) return std::nullopt;
    std::vector<MultiStaff> r;
    for (int k = 0; k < ft; ++k) r.emplace_back(std::vector<StaffPtr>{flat[k]}, std::vector<RotatedBoundingBox>{});
    for (int k = ft; k < end; k += period)
        r.emplace_back(std::vector<StaffPtr>(flat.begin() + k, flat.begin() + std::min(end, k + period)),
                       std::vector<RotatedBoundingBox>{});
    for (int k = end; k < (int)flat.size(); ++k)
        r.emplace_back(std::vector<StaffPtr>{flat[k]}, std::vector<RotatedBoundingBox>{});
    return r;
}

std::optional<MultiStaff> convert_to_layout(const MultiStaff& row, const Layout& layout) {
    if (layout_of(row) == layout) return row;
    std::vector<StaffPtr> singles;
    for (auto& s : row.staffs) {
        if (s->is_grandstaff) {
            auto parts = s->split();
            if (!parts) return std::nullopt;
            singles.push_back(parts->first);
            singles.push_back(parts->second);
        } else {
            singles.push_back(s);
        }
    }
    size_t it = 0;
    std::vector<StaffPtr> staffs;
    for (bool g : layout) {
        if (it >= singles.size()) return std::nullopt;  // StopIteration in Python
        auto staff = singles[it++];
        if (g) {
            if (it >= singles.size()) return std::nullopt;
            auto lower = singles[it++];
            if (!vertical_gap(*staff, *lower)) return std::nullopt;
            staff = staff->merge(*lower);
        }
        staffs.push_back(staff);
    }
    return MultiStaff(staffs, row.connections, row.certain);
}

std::vector<MultiStaff> unify_grand_staffs(const std::vector<MultiStaff>& staffs) {
    std::set<int> per;
    for (auto& row : staffs) {
        int n = 0;
        for (auto& s : row.staffs) n += s->is_grandstaff ? 2 : 1;
        per.insert(n);
    }
    if (per.size() != 1) return staffs;
    Counter c;
    for (auto& row : staffs) c.add(layout_of(row));
    auto layout = most_common(c);
    if (!layout) return staffs;
    std::vector<MultiStaff> result;
    for (auto& row : staffs) {
        auto conv = convert_to_layout(row, *layout);
        if (!conv) return staffs;
        result.push_back(*conv);
    }
    return result;
}

}  // namespace

std::vector<MultiStaff> repair_systems(const std::vector<MultiStaff>& input) {
    auto staffs = unify_grand_staffs(input);
    std::vector<MultiStaff> out;
    if (is_uniform(staffs) && staffs[0].staffs.size() > 1) {
        out = staffs;
    } else {
        auto layout = common_layout(staffs);
        std::vector<MultiStaff> repaired;
        if (!layout) repaired = staffs;
        else repaired = repair(staffs, *layout, false, is_shown_by_mixed(staffs, *layout));
        bool any_certain = false;
        for (auto& r : staffs) any_certain = any_certain || r.certain;
        std::optional<std::vector<MultiStaff>> regrouped;
        if (!is_uniform(repaired) && !any_certain) regrouped = regroup_by_pattern(staffs);
        if (regrouped) out = *regrouped;
        else out = layout ? drop_single_at_end(repaired, *layout) : repaired;
    }
    std::string sizes;
    for (auto& r : out) sizes += std::to_string(r.staffs.size()) + " ";
    log("Systems after the repair of the layout: " + sizes);
    return out;
}

}  // namespace homr
