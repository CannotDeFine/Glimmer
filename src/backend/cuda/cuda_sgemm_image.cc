#include "internal/cuda_sgemm_image.h"

#include <array>

namespace glimmer::backend::cuda {
namespace {
constexpr std::array kArchitectures{CudaGemmArchitecture::kSm70, CudaGemmArchitecture::kSm80};

#ifdef GLIMMER_HAS_CUTLASS_SGEMM
constexpr char kSm70Tile64[] = {
#include "cuda_sgemm_ptx.inc"
};
constexpr char kSm70Tile32[] = {
#include "cuda_sgemm_tile32_ptx.inc"
};
constexpr char kSm70Tile32Sharded[] = {
#include "cuda_sgemm_tile32_sharded_ptx.inc"
};
constexpr char kSm80Tile64[] = {
#include "cuda_sgemm_sm80_ptx.inc"
};
constexpr char kSm80Tile32[] = {
#include "cuda_sgemm_tile32_sm80_ptx.inc"
};
constexpr char kSm80Tile32Sharded[] = {
#include "cuda_sgemm_tile32_sharded_sm80_ptx.inc"
};

template <std::size_t Size>
constexpr std::string_view text(const char (&image)[Size]) noexcept {
    return {image, Size - 1};
}
#endif
}  // namespace

std::string_view cuda_sgemm_image(unsigned int tile_side,
                                  CudaGemmArchitecture architecture) noexcept {
#ifdef GLIMMER_HAS_CUTLASS_SGEMM
    const bool is_sm80 = architecture == CudaGemmArchitecture::kSm80;
    if (tile_side == 64) return is_sm80 ? text(kSm80Tile64) : text(kSm70Tile64);
    if (tile_side == 32) return is_sm80 ? text(kSm80Tile32) : text(kSm70Tile32);
#else
    (void)tile_side;
    (void)architecture;
#endif
    return {};
}

std::string_view cuda_sgemm_sharded_image(unsigned int tile_side,
                                          CudaGemmArchitecture architecture) noexcept {
#ifdef GLIMMER_HAS_CUTLASS_SGEMM
    if (tile_side == 32)
        return architecture == CudaGemmArchitecture::kSm80 ? text(kSm80Tile32Sharded)
                                                           : text(kSm70Tile32Sharded);
#else
    (void)tile_side;
    (void)architecture;
#endif
    return {};
}

bool cuda_sgemm_is_built(unsigned int tile_side, bool is_sharded) noexcept {
    for (const auto architecture : kArchitectures) {
        const auto image = is_sharded ? cuda_sgemm_sharded_image(tile_side, architecture)
                                      : cuda_sgemm_image(tile_side, architecture);
        if (image.empty()) return false;
    }
    return true;
}
}  // namespace glimmer::backend::cuda
