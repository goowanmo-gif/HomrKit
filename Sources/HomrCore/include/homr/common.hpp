// homr C++ port. Based on homr (https://github.com/liebharc/homr), licensed under
// AGPL-3.0 with the homr app permission (see LICENSE and LICENSE_EXCEPTION.md).
#pragma once

#include <algorithm>
#include <cmath>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <opencv2/core.hpp>

namespace homr {

using Point2 = std::pair<double, double>;
using PointMapping = std::function<Point2(Point2)>;

// Python's round(): half to even.
inline double pyround(double v) { return std::nearbyint(v); }
inline long pyround_int(double v) { return static_cast<long>(std::nearbyint(v)); }

// numpy.median
template <typename T>
inline double median(std::vector<T> values) {
    if (values.empty()) return std::nan("");
    std::sort(values.begin(), values.end());
    size_t n = values.size();
    if (n % 2 == 1) return static_cast<double>(values[n / 2]);
    return (static_cast<double>(values[n / 2 - 1]) + static_cast<double>(values[n / 2])) / 2.0;
}

template <typename T>
inline double mean(const std::vector<T>& values) {
    if (values.empty()) return std::nan("");
    double s = 0;
    for (auto& v : values) s += static_cast<double>(v);
    return s / static_cast<double>(values.size());
}

// Python floor division and modulo for ints.
inline long floordiv(long a, long b) {
    long q = a / b;
    if ((a % b != 0) && ((a < 0) != (b < 0))) --q;
    return q;
}
inline long pymod(long a, long b) {
    long r = a % b;
    if (r != 0 && ((r < 0) != (b < 0))) r += b;
    return r;
}
// Python's // for floats
inline double floordivf(double a, double b) { return std::floor(a / b); }

void log(const std::string& message);

}  // namespace homr
