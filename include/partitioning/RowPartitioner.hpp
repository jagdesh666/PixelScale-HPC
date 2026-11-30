#pragma once
#include <vector>
#include <stdexcept>

namespace pixelscale {

struct RowPartition {
    int rank = 0;
    int start_row = 0;
    int num_rows = 0;
    int byte_offset = 0;
    int byte_count = 0;
};

class RowPartitioner {
public:
    static std::vector<RowPartition> compute(int total_height, int width, int channels, int world_size) {
        if (world_size <= 0 || total_height < world_size) {
            throw std::invalid_argument("Image height must be >= MPI world size.");
        }

        std::vector<RowPartition> parts(world_size);
        int base_rows = total_height / world_size;
        int remainder = total_height % world_size;
        int row_stride_bytes = width * channels;

        int current_row = 0;
        for (int r = 0; r < world_size; ++r) {
            int rows = base_rows + (r < remainder ? 1 : 0);
            parts[r].rank = r;
            parts[r].start_row = current_row;
            parts[r].num_rows = rows;
            parts[r].byte_offset = current_row * row_stride_bytes;
            parts[r].byte_count = rows * row_stride_bytes;
            current_row += rows;
        }
        return parts;
    }
};

} // namespace pixelscale
