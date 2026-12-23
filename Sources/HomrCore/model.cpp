// Port of homr/model.py
#include "homr/model.hpp"

#include <map>
#include <stdexcept>

namespace homr {

StaffPoint::StaffPoint(double x_, std::vector<double> y_, double a) : x(x_), y(std::move(y_)), angle(a) {
    if (y.size() % constants::number_of_lines_on_a_staff != 0)
        throw std::runtime_error("A staff must consist of 5, 10, ... lines");
    std::vector<double> d;
    for (size_t i = 1; i < y.size(); ++i) d.push_back(y[i] - y[i - 1]);
    average_unit_size = mean(d);
}

StaffPoint StaffPoint::merge(const StaffPoint& o) const {
    if (std::abs(x - o.x) > 1e-3) throw std::runtime_error("Can't merge points at different positions");
    std::vector<double> ys = y;
    ys.insert(ys.end(), o.y.begin(), o.y.end());
    std::sort(ys.begin(), ys.end());
    return StaffPoint(x, ys, (angle + o.angle) / 2);
}

int StaffPoint::find_position_in_unit_sizes(const Point2& center) const {
    size_t idx = 0;
    double best = std::abs(y[0] - center.second);
    for (size_t i = 1; i < y.size(); ++i) {
        double d = std::abs(y[i] - center.second);
        if (d < best) {
            best = d;
            idx = i;
        }
    }
    double distance = y[idx] - center.second;
    long in_units = pyround_int(2 * distance / average_unit_size);
    return (int)(2 * ((long)y.size() - (long)idx) + in_units - 1);
}

StaffPoint StaffPoint::transform_coordinates(const PointMapping& f) const {
    std::vector<double> xs, ys;
    for (double v : y) {
        auto p = f({x, v});
        xs.push_back(p.first);
        ys.push_back(p.second);
    }
    return StaffPoint(mean(xs), ys, angle);
}

Staff::Staff(std::vector<StaffPoint> g) : grid(std::move(g)) {
    min_x = grid.front().x;
    max_x = grid.back().x;
    min_y = 1e300;
    max_y = -1e300;
    std::vector<double> units;
    for (auto& p : grid) {
        min_y = std::min(min_y, *std::min_element(p.y.begin(), p.y.end()));
        max_y = std::max(max_y, *std::max_element(p.y.begin(), p.y.end()));
        units.push_back(p.average_unit_size);
    }
    average_unit_size = median(units);
    y_tolerance = constants::max_number_of_ledger_lines * average_unit_size;
}

bool Staff::is_on_staff_zone(const Point2& c) const {
    auto p = get_at(c.first);
    if (!p) return false;
    if (c.second > p->y.back() + y_tolerance || c.second < p->y.front() - y_tolerance) return false;
    return true;
}

StaffPtr Staff::merge(const Staff& other) const {
    std::map<long, const StaffPoint*> a, b;
    for (auto& p : grid) a[pyround_int(p.x)] = &p;
    for (auto& p : other.grid) b[pyround_int(p.x)] = &p;
    std::vector<StaffPoint> g;
    for (auto& [x, p] : a) {
        auto it = b.find(x);
        if (it != b.end()) g.push_back(p->merge(*it->second));
    }
    auto result = std::make_shared<Staff>(g);
    result->symbols = symbols;
    result->symbols.insert(result->symbols.end(), other.symbols.begin(), other.symbols.end());
    result->is_grandstaff = true;
    return result;
}

std::optional<std::pair<StaffPtr, StaffPtr>> Staff::split() const {
    const int lines = constants::number_of_lines_on_a_staff;
    std::vector<const StaffPoint*> g;
    for (auto& p : grid)
        if ((int)p.y.size() == 2 * lines) g.push_back(&p);
    if (g.empty()) return std::nullopt;
    std::vector<StaffPoint> up, lo;
    std::vector<double> bounds;
    for (auto p : g) {
        up.emplace_back(p->x, std::vector<double>(p->y.begin(), p->y.begin() + lines), p->angle);
        lo.emplace_back(p->x, std::vector<double>(p->y.begin() + lines, p->y.end()), p->angle);
        bounds.push_back((p->y[lines - 1] + p->y[lines]) / 2);
    }
    auto upper = std::make_shared<Staff>(up), lower = std::make_shared<Staff>(lo);
    double boundary = median(bounds);
    for (auto& s : symbols) (s->center.second < boundary ? upper : lower)->add_symbol(s);
    return std::make_pair(upper, lower);
}

const StaffPoint* Staff::get_at(double x) const {
    const StaffPoint* closest = &grid[0];
    double best = std::abs(grid[0].x - x);
    for (auto& p : grid) {
        double d = std::abs(p.x - x);
        if (d < best) {
            best = d;
            closest = &p;
        }
    }
    if (best > constants::staff_position_tolerance) return nullptr;
    return closest;
}

std::vector<std::shared_ptr<Note>> Staff::get_notes() const {
    std::vector<std::shared_ptr<Note>> r;
    for (auto& s : symbols)
        if (s->kind() == SymbolKind::Note) r.push_back(std::static_pointer_cast<Note>(s));
    return r;
}

StaffPtr Staff::extend_to_x_range(double mn, double mx) const {
    auto g = grid;
    if (mn >= 0 && mn < g.front().x) g.insert(g.begin(), StaffPoint(mn, g.front().y, g.front().angle));
    if (mx >= 0 && mx > g.back().x) g.push_back(StaffPoint(mx, g.back().y, g.back().angle));
    return std::make_shared<Staff>(g);
}

StaffPtr Staff::transform_coordinates(const PointMapping& f) const {
    std::vector<StaffPoint> g;
    for (auto& p : grid) g.push_back(p.transform_coordinates(f));
    auto c = std::make_shared<Staff>(g);
    for (auto& s : symbols) c->symbols.push_back(s->transform_coordinates(f));
    c->is_grandstaff = is_grandstaff;
    return c;
}

MultiStaff::MultiStaff(std::vector<StaffPtr> s, std::vector<RotatedBoundingBox> c, bool cert)
    : staffs(std::move(s)), connections(std::move(c)), certain(cert) {
    std::stable_sort(staffs.begin(), staffs.end(), [](auto& a, auto& b) { return a->min_y < b->min_y; });
}

MultiStaff MultiStaff::merge(const MultiStaff& other) const {
    std::vector<StaffPtr> us;
    std::vector<RotatedBoundingBox> uc;
    auto add_s = [&](const StaffPtr& s) {
        if (std::find(us.begin(), us.end(), s) == us.end()) us.push_back(s);
    };
    auto add_c = [&](const RotatedBoundingBox& c) {
        if (std::find(uc.begin(), uc.end(), c) == uc.end()) uc.push_back(c);
    };
    for (auto& s : staffs) add_s(s);
    for (auto& s : other.staffs) add_s(s);
    for (auto& c : connections) add_c(c);
    for (auto& c : other.connections) add_c(c);
    return MultiStaff(us, uc);
}

std::vector<MultiStaff> MultiStaff::break_apart() const {
    std::vector<MultiStaff> r;
    for (auto& s : staffs) r.emplace_back(std::vector<StaffPtr>{s}, std::vector<RotatedBoundingBox>{});
    return r;
}

}  // namespace homr
