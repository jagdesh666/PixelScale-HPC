#pragma once
#include <algorithm>

namespace pixelscale {

enum class BorderMode {
    CONSTANT,
    REPLICATE,
    REFLECT
};

class BorderPolicy {
public:
    static inline int get_coordinate(int p, int max_len, BorderMode mode) {
        if (p >= 0 && p < max_len) {
            return p;
        }

        switch (mode) {
            case BorderMode::REPLICATE:
                return std::clamp(p, 0, max_len - 1);

            case BorderMode::REFLECT: {
                if (max_len == 1) return 0;
                while (p < 0 || p >= max_len) {
                    if (p < 0) {
                        p = -p - 1;
                    } else if (p >= max_len) {
                        p = 2 * max_len - 1 - p;
                    }
                }
                return p;
            }

            case BorderMode::CONSTANT:
            default:
                return -1;
        }
    }
};

} // namespace pixelscale
