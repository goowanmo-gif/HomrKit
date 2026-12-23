// Port of homr/model.py
#pragma once

#include "homr/bounding_boxes.hpp"

namespace homr {

namespace constants {
constexpr int number_of_lines_on_a_staff = 5;
constexpr int max_number_of_ledger_lines = 4;
inline double tolerance_for_staff_line_detection(double u) { return u / 3; }
inline double max_line_gap_size(double u) { return 5 * u; }
inline double is_short_line(double u) { return u / 5; }
inline double is_short_connected_line(double u) { return 2 * u; }
inline double bar_line_max_width(double u) { return 2 * u; }
inline double bar_line_min_height(double u) { return 3 * u; }
inline double black_spot_removal_threshold(double u) { return 2 * u; }
constexpr int staff_line_segment_x_tolerance = 10;
constexpr int duration_of_quarter = 16;
constexpr int image_noise_limit = 50;
constexpr int staff_position_tolerance = 50;
constexpr int max_angle_for_lines_to_be_parallel = 10;
constexpr double NOTEHEAD_SIZE_RATIO = 1.285714;
}  // namespace constants

struct InputPredictions {
    cv::Mat original, preprocessed, notehead, symbols, staff, clefs_keys, stems_rest;
};

enum class SymbolKind { Accidental, Rest, Note, BarLine, Clef };
enum class StemDirection { Up = 1, Down = 2 };

struct SymbolOnStaff {
    Point2 center;
    explicit SymbolOnStaff(Point2 c) : center(c) {}
    virtual ~SymbolOnStaff() = default;
    virtual SymbolKind kind() const = 0;
    virtual std::shared_ptr<SymbolOnStaff> copy() const = 0;
    std::shared_ptr<SymbolOnStaff> transform_coordinates(const PointMapping& f) const {
        auto c = copy();
        c->center = f(center);
        return c;
    }
};
using SymbolPtr = std::shared_ptr<SymbolOnStaff>;

struct Accidental : SymbolOnStaff {
    BoundingBox box;
    int position;
    Accidental(BoundingBox b, int p) : SymbolOnStaff(b.center), box(std::move(b)), position(p) {}
    SymbolKind kind() const override { return SymbolKind::Accidental; }
    SymbolPtr copy() const override { return std::make_shared<Accidental>(box, position); }
};

struct Rest : SymbolOnStaff {
    BoundingBox box;
    bool has_dot = false;
    explicit Rest(BoundingBox b) : SymbolOnStaff(b.center), box(std::move(b)) {}
    SymbolKind kind() const override { return SymbolKind::Rest; }
    SymbolPtr copy() const override { return std::make_shared<Rest>(box); }
};

struct Note : SymbolOnStaff {
    BoundingEllipse box;
    int position;
    bool has_dot = false;
    std::optional<RotatedBoundingBox> stem;
    std::optional<StemDirection> stem_direction;
    std::vector<RotatedBoundingBox> beams, flags;
    Note(BoundingEllipse b, int p, std::optional<RotatedBoundingBox> s, std::optional<StemDirection> d)
        : SymbolOnStaff(b.center), box(std::move(b)), position(p), stem(std::move(s)), stem_direction(d) {}
    SymbolKind kind() const override { return SymbolKind::Note; }
    SymbolPtr copy() const override { return std::make_shared<Note>(box, position, stem, stem_direction); }
};

struct BarLine : SymbolOnStaff {
    RotatedBoundingBox box;
    explicit BarLine(RotatedBoundingBox b) : SymbolOnStaff(b.center), box(std::move(b)) {}
    BarLine(RotatedBoundingBox b, Point2 c) : SymbolOnStaff(c), box(std::move(b)) {}
    SymbolKind kind() const override { return SymbolKind::BarLine; }
    SymbolPtr copy() const override { return std::make_shared<BarLine>(box, center); }
};

struct Clef : SymbolOnStaff {
    BoundingBox box;
    explicit Clef(BoundingBox b) : SymbolOnStaff(b.center), box(std::move(b)) {}
    SymbolKind kind() const override { return SymbolKind::Clef; }
    SymbolPtr copy() const override { return std::make_shared<Clef>(box); }
};

struct StaffPoint {
    double x;
    std::vector<double> y;
    double angle;
    double average_unit_size;
    StaffPoint(double x, std::vector<double> y, double angle);
    StaffPoint merge(const StaffPoint& other) const;
    int find_position_in_unit_sizes(const Point2& center) const;
    StaffPoint transform_coordinates(const PointMapping& f) const;
};

struct Staff;
using StaffPtr = std::shared_ptr<Staff>;

struct Staff {
    std::vector<StaffPoint> grid;
    double min_x, max_x, min_y, max_y;
    double average_unit_size;
    std::vector<SymbolPtr> symbols;
    bool is_grandstaff = false;
    double y_tolerance;

    explicit Staff(std::vector<StaffPoint> grid);
    bool is_on_staff_zone(const Point2& center) const;
    StaffPtr merge(const Staff& other) const;
    std::optional<std::pair<StaffPtr, StaffPtr>> split() const;
    void add_symbol(SymbolPtr s) { symbols.push_back(std::move(s)); }
    const StaffPoint* get_at(double x) const;
    std::vector<std::shared_ptr<Note>> get_notes() const;
    StaffPtr extend_to_x_range(double min_x, double max_x) const;
    StaffPtr copy() const { return std::make_shared<Staff>(grid); }
    StaffPtr transform_coordinates(const PointMapping& f) const;
};

struct MultiStaff {
    std::vector<StaffPtr> staffs;
    std::vector<RotatedBoundingBox> connections;
    bool certain = false;
    MultiStaff(std::vector<StaffPtr> staffs, std::vector<RotatedBoundingBox> connections, bool certain = false);
    MultiStaff merge(const MultiStaff& other) const;
    std::vector<MultiStaff> break_apart() const;
};

}  // namespace homr
