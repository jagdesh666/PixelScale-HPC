#include "utils/MemoryMonitor.hpp"

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#endif

namespace pixelscale {

MemoryStats MemoryMonitor::get_process_memory() {
    MemoryStats stats;
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        stats.current_rss_mb = static_cast<double>(pmc.WorkingSetSize) / (1024.0 * 1024.0);
        stats.peak_rss_mb    = static_cast<double>(pmc.PeakWorkingSetSize) / (1024.0 * 1024.0);
    }
#endif
    return stats;
}

bool MemoryMonitor::check_memory_budget(size_t required_bytes, double max_limit_mb) {
    if (max_limit_mb <= 0.0) return true; // Unlimited
    MemoryStats current = get_process_memory();
    double req_mb = static_cast<double>(required_bytes) / (1024.0 * 1024.0);
    return (current.current_rss_mb + req_mb) <= max_limit_mb;
}

} // namespace pixelscale
