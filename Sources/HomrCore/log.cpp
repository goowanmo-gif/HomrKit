#include <cstdio>
#include <mutex>

#include "homr/common.hpp"

namespace homr {
static std::function<void(const std::string&)> g_logger;
void set_logger(std::function<void(const std::string&)> f) { g_logger = std::move(f); }
void log(const std::string& m) {
    if (g_logger) g_logger(m);
    else fprintf(stderr, "%s\n", m.c_str());
}
}  // namespace homr
