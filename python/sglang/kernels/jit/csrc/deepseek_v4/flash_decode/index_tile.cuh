#pragma once
#include "cutlass/cutlass.h"
namespace flash_kv {
// Plain BF16 landing layout, used only after the query GEMM scratch retires.
template <int Columns, int Rows = 32>
struct IndexSharedTileLayout {
  static_assert(Columns == 128 || Columns == 256);
  static_assert(Rows == 16 || Rows == 32);
  static constexpr int kRows = Rows, kColumns = Columns, kBytes = kRows * kColumns * 2;
  CUTLASS_HOST_DEVICE static constexpr int element_offset(int row, int column) {
    return row * kColumns + column;
  }
  CUTLASS_HOST_DEVICE static constexpr int query_row_offset(int batch_id, int m_tile) {
    return element_offset(batch_id - m_tile * kRows, 0);
  }
};
using IndexSharedTile = IndexSharedTileLayout<128>;
}  // namespace flash_kv
