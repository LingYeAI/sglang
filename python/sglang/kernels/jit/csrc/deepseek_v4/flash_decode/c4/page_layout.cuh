#pragma once

#ifdef __CUDACC__
#define FLASH_PAGE_CONSTEXPR __host__ __device__ static constexpr
#else
#define FLASH_PAGE_CONSTEXPR static constexpr
#endif

namespace flash_kv {
// Compressed KV pages contain [576-byte payloads | 8-byte scale packs | alignment tail].
// SWA128 and compressed MAIN64 deliberately instantiate separate layouts.
template <int PageBits>
struct CompressedPageLayout {
  static_assert(sizeof(long long) == 8, "Compressed KV offsets require signed 64-bit integers");
  static_assert(
      PageBits == 6 || PageBits == 7 || PageBits == 8, "Compressed KV supports 64, 128 or 256 entries per page");
  static constexpr int Entries = 1 << PageBits;
  static constexpr int PageBytes = ((584 * Entries + 575) / 576) * 576;
  FLASH_PAGE_CONSTEXPR long long value_offset(long long slot) {
    return (slot >> PageBits) * PageBytes + (slot & (Entries - 1)) * 576;
  }
  FLASH_PAGE_CONSTEXPR long long scale_offset(long long slot) {
    return (slot >> PageBits) * PageBytes + 576 * Entries + (slot & (Entries - 1)) * 8;
  }
};
}  // namespace flash_kv
#undef FLASH_PAGE_CONSTEXPR
