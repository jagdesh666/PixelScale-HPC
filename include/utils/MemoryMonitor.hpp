#pragma once
#include <cstddef>
#include <string>

namespace pixelscale {

struct MemoryStats {
    double current_rss_mb = 0.0;
    double peak_rss_mb = 0.0;
};

class MemoryMonitor {
public:
    static MemoryStats get_process_memory();
    static bool check_memory_budget(size_t required_bytes, double max_limit_mb);
};

} // namespace pixelscale
