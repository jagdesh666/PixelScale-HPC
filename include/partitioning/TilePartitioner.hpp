#pragma once
#include <vector>
#include <algorithm>
#include <stdexcept>

namespace pixelscale {

struct Tile2D {
    int id = 0;
    int start_x = 0;
    int start_y = 0;
    int width = 0;
    int height = 0;
};

struct GridPartition2D {
    int rank = 0;
    int coord_y = 0;
    int coord_x = 0;
    int start_x = 0;
    int start_y = 0;
    int width = 0;
    int height = 0;
};

class TilePartitioner {
public:
    // Decompose a 2D region into sub-tiles for cache-blocked OpenMP processing
    static std::vector<Tile2D> generate_subtiles(int region_w, int region_h,
                                                 int tile_w, int tile_h) {
        std::vector<Tile2D> tiles;
        int id = 0;
        for (int y = 0; y < region_h; y += tile_h) {
            int h = std::min(tile_h, region_h - y);
            for (int x = 0; x < region_w; x += tile_w) {
                int w = std::min(tile_w, region_w - x);
                tiles.push_back(Tile2D{id++, x, y, w, h});
            }
        }
        return tiles;
    }

    // 1D split helper handling uneven remainders
    static void split_1d(int total, int parts, int coord, int& start, int& len) {
        int base = total / parts;
        int rem = total % parts;
        len = base + (coord < rem ? 1 : 0);
        start = coord * base + std::min(coord, rem);
    }
};

} // namespace pixelscale
