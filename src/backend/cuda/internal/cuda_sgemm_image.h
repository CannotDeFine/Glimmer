#pragma once

#include <optional>
#include <string_view>

namespace glimmer::backend::cuda {
// Each private GEMM image targets one device architecture. kSm70 is compute_70
// PTX; kSm80 is compute_80 PTX whose FP32 kernels use a cp.async mainloop.
enum class CudaGemmArchitecture : unsigned char { kSm70, kSm80 };

// Exact qualified targets only: 7.0 -> kSm70 and 8.0 -> kSm80. On 8.0, a
// portable selection loads the kSm70 image for diagnostic comparison. Every
// other device has no provider image.
[[nodiscard]] constexpr std::optional<CudaGemmArchitecture> cuda_gemm_architecture(
    int major, int minor, bool uses_portable_image = false) noexcept {
    if (major == 7 && minor == 0) return CudaGemmArchitecture::kSm70;
    if (major == 8 && minor == 0)
        return uses_portable_image ? CudaGemmArchitecture::kSm70 : CudaGemmArchitecture::kSm80;
    return std::nullopt;
}

// Trusted immutable build input, not application-provided executable bytes.
// Empty when the optional provider was not built or the tile family has no
// image. NUL-terminated when present.
[[nodiscard]] std::string_view cuda_sgemm_image(unsigned int tile_side,
                                                CudaGemmArchitecture architecture) noexcept;
[[nodiscard]] std::string_view cuda_sgemm_sharded_image(unsigned int tile_side,
                                                        CudaGemmArchitecture architecture) noexcept;
// True only when every architecture's image exists for this tile family, so a
// configuration accepted before the device is known cannot fail for lack of
// an image at preparation.
[[nodiscard]] bool cuda_sgemm_is_built(unsigned int tile_side, bool is_sharded) noexcept;
}  // namespace glimmer::backend::cuda
