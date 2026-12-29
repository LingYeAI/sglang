#include "../projection/launch.cuh"
#include "common.h"

namespace sail_c128 {

extern "C" int init_projection() {
  return flash_projection::init_projection<false>();
}

extern "C" int launch_projection(Buffers const* b, cudaStream_t stream, int rows) {
  return flash_projection::launch_projection<false>(b, stream, rows);
}

}  // namespace sail_c128
