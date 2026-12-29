#pragma once
#include <cstdint>
namespace flash_kv {
// FP32 positive bit order is numeric order. At magnitudes>=1, FP4's normal
// exponent/one-mantissa encoding is rounded by adding half a mantissa step
// minus one bit. This keeps the reference rounding rule for midpoints.
// The subnormal region needs the 0.25/0.75 thresholds explicitly.
// The caller keeps the original fminf(fabsf(x),6) operation, including its
// device-specific NaN behavior. A surviving NaN makes every comparison false.
SGL_DEVICE uint8_t fp4_threshold_bits(uint32_t magnitude, bool negative) {
  uint32_t index = ((magnitude + 0x001fffffu) - 0x3f000000u) >> 22;
  if (magnitude < 0x3f800000u) index = uint32_t(magnitude > 0x3e800000u) + uint32_t(magnitude > 0x3f400000u);
  if (magnitude > 0x40c00000u) index = 0;
  if (negative && index != 0) index |= 8;
  return uint8_t(index);
}
}  // namespace flash_kv
