/******************************************************************************
 * gemm_v1.cpp — minimal NT GEMM prototype for mars-hctlass-dsl
 *
 *   C[M,N] = A[M,K] * B[N,K]^T     (fp16 in/out, fp32 accumulate)
 *
 * Targets Mars htcore1000 via cute (C++ port) + hctlass HPCC MMA atoms:
 *   - MMA atom: HPCC_16x16x16_F32F16F16F32 (64-lane warp, 16x16x16 wmma)
 *   - TiledMMA: warps tiled along M (kNWarps x 1 x 1)
 *   - gmem->smem: UniversalCopy<uint128_t> tiled copy (synchronous; Mars has
 *     no true cp.async — HPCC_CP_ASYNC_CACHEGLOBAL is a sync stub)
 *   - smem->reg:  UniversalCopy<uint64_t> via make_tiled_copy_A/B
 *   - pipeline:   multi-stage-less v1 (single buffer + __syncthreads)
 *
 * This file is the hand-written reference that the mars-hctlass-dsl codegen
 * will later emit automatically.
 ******************************************************************************/
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/tensor.hpp>
#include <hctlass/hctlass.h>
#include <hctlass/array.h>
#include <hctlass/numeric_types.h>
#include <hcr/hc_runtime_api.h>

using namespace cute;

using Element = hctlass::half_t;
using ElementAcc = float;

template <int kBlockM_, int kBlockN_, int kBlockK_, int kNWarps_>
struct GemmTraits {
  static constexpr int kBlockM = kBlockM_;
  static constexpr int kBlockN = kBlockN_;
  static constexpr int kBlockK = kBlockK_;
  static constexpr int kNWarps = kNWarps_;
  static constexpr int kNThreads = kNWarps_ * 64;  // Mars warp = 64 lanes

  using MMA_Atom_16x16x16 = MMA_Atom<HPCC_16x16x16_F32F16F16F32>;
  using TiledMma = TiledMMA<MMA_Atom_16x16x16,
                            Layout<Shape<Int<kNWarps_>, _1, _1>>,
                            Layout<Shape<_1, _1, _1>>>;

  // gmem->smem copy atom: 128-bit (8 x fp16)
  using GmemCopyAtom = Copy_Atom<UniversalCopy<uint128_t>, Element>;
  // smem->reg copy atom: 64-bit (4 x fp16)
  using SmemCopyAtom = Copy_Atom<UniversalCopy<uint64_t>, Element>;

  // smem layouts: row-major tiles, no swizzle (v1)
  using SmemLayoutA = decltype(tile_to_shape(
      Layout<Shape<_16, Int<kBlockK_>>, Stride<Int<kBlockK_>, _1>>{},
      Shape<Int<kBlockM_>, Int<kBlockK_>>{}));
  using SmemLayoutB = decltype(tile_to_shape(
      Layout<Shape<_16, Int<kBlockK_>>, Stride<Int<kBlockK_>, _1>>{},
      Shape<Int<kBlockN_>, Int<kBlockK_>>{}));
  using SmemLayoutC = decltype(tile_to_shape(
      Layout<Shape<_16, Int<kBlockN_>>, Stride<Int<kBlockN_>, _1>>{},
      Shape<Int<kBlockM_>, Int<kBlockN_>>{}));
};

template <typename Traits>
__global__ void __launch_bounds__(Traits::kNThreads)
gemm_nt_kernel(const Element *__restrict__ A,
               const Element *__restrict__ B,
               Element *__restrict__ C,
               int M, int N, int K,
               int ldA, int ldB, int ldC) {
  constexpr int kBlockM = Traits::kBlockM;
  constexpr int kBlockN = Traits::kBlockN;
  constexpr int kBlockK = Traits::kBlockK;
  constexpr int kNWarps = Traits::kNWarps;

  const int tidx = threadIdx.x;
  const int bidm = blockIdx.y;
  const int bidn = blockIdx.x;

  using SmemLayoutA_t = typename Traits::SmemLayoutA;
  using SmemLayoutB_t = typename Traits::SmemLayoutB;
  constexpr int kSmemA = kBlockM * kBlockK;  // plain row-major, no padding
  constexpr int kSmemB = kBlockN * kBlockK;
  __shared__ Element smemA[kSmemA];
  __shared__ Element smemB[kSmemB];

  Tensor sA = make_tensor(make_smem_ptr(smemA), SmemLayoutA_t{});
  Tensor sB = make_tensor(make_smem_ptr(smemB), SmemLayoutB_t{});

  // ---- gmem->smem tiled copy setup ----
  // 8 fp16 per 128-bit load; threads-per-row = kBlockK/8
  constexpr int kGmemElemsPerLoad = 8;
  constexpr int kGmemThreadsPerRow = kBlockK / kGmemElemsPerLoad;
  auto gmem_tiled_copy = make_tiled_copy(
      typename Traits::GmemCopyAtom{},
      Layout<Shape<Int<Traits::kNThreads / kGmemThreadsPerRow>, Int<kGmemThreadsPerRow>>,
             Stride<Int<kGmemThreadsPerRow>, _1>>{},
      Layout<Shape<_1, Int<kGmemElemsPerLoad>>>{});
  auto gmem_thr_copy = gmem_tiled_copy.get_thread_slice(tidx);

  // ---- MMA setup ----
  typename Traits::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tidx);
  Tensor tSrA = thr_mma.partition_fragment_A(sA);  // (MMA, MMA_M, MMA_K)
  Tensor tSrB = thr_mma.partition_fragment_B(sB);  // (MMA, MMA_N, MMA_K)
  Tensor acc = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});

  auto smem_tiled_copy_A = make_tiled_copy_A(typename Traits::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_A = smem_tiled_copy_A.get_thread_slice(tidx);
  Tensor tSsA = smem_thr_copy_A.partition_S(sA);
  Tensor tSrA_view = smem_thr_copy_A.retile_D(tSrA);
  auto smem_tiled_copy_B = make_tiled_copy_B(typename Traits::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_B = smem_tiled_copy_B.get_thread_slice(tidx);
  Tensor tSsB = smem_thr_copy_B.partition_S(sB);
  Tensor tSrB_view = smem_thr_copy_B.retile_D(tSrB);

  // zero accumulator
  CUTE_UNROLL
  for (int i = 0; i < size(acc); ++i) acc(i) = 0.0f;

  const Element *pA = A + bidm * kBlockM * ldA;
  const Element *pB = B + bidn * kBlockN * ldB;

  // ---- K loop ----
  for (int k0 = 0; k0 < K; k0 += kBlockK) {
    Tensor gA = make_tensor(make_gmem_ptr(pA + k0),
                            Shape<Int<kBlockM>, Int<kBlockK>>{},
                            make_stride(ldA, _1{}));
    Tensor gB = make_tensor(make_gmem_ptr(pB + k0),
                            Shape<Int<kBlockN>, Int<kBlockK>>{},
                            make_stride(ldB, _1{}));
    Tensor tAgA = gmem_thr_copy.partition_S(gA);
    Tensor tAsA = gmem_thr_copy.partition_D(sA);
    Tensor tBgB = gmem_thr_copy.partition_S(gB);
    Tensor tBsB = gmem_thr_copy.partition_D(sB);

    cute::copy(gmem_tiled_copy, tAgA, tAsA);
    cute::copy(gmem_tiled_copy, tBgB, tBsB);
    __syncthreads();

    cute::copy(smem_tiled_copy_A, tSsA, tSrA_view);
    cute::copy(smem_tiled_copy_B, tSsB, tSrB_view);
    __syncthreads();

    // register-level GEMM over the kBlockK/16 atom steps (FA2-proven call form)
    CUTE_UNROLL
    for (int k = 0; k < size<2>(tSrA); ++k) {
      cute::gemm(tiled_mma, tSrA(_, _, k), tSrB(_, _, k), acc);
    }
  }

  // ---- Epilogue: acc(fp32) -> fp16 -> gmem C ----
  // Hand-coded store using the decoded HPCC 16x16x16 C-fragment mapping:
  //   lane t (within warp), warp w:
  //     C[row = 16*(kNWarps*mm + w) + (t % 16),
  //       col = 16*nn + 4*(t / 16) + v]  += acc(v, mm, nn)
  // (row = lane%16 confirmed by FA2's Partialreduce xor-16/32/48 row-stats
  //  reduction; col-major fragment index space per MMA_Traits CLayout.)
  const int w = tidx / 64;
  const int t = tidx % 64;
  const int lane_row = t % 16;
  const int lane_colbase = 4 * (t / 16);

  Element *pC = C + bidm * kBlockM * ldC + bidn * kBlockN;
  CUTE_UNROLL
  for (int mm = 0; mm < size<1>(acc); ++mm) {
    CUTE_UNROLL
    for (int nn = 0; nn < size<2>(acc); ++nn) {
      CUTE_UNROLL
      for (int v = 0; v < size<0>(acc); ++v) {
        const int row = 16 * (kNWarps * mm + w) + lane_row;
        const int col = 16 * nn + lane_colbase + v;
        pC[row * ldC + col] = static_cast<Element>(acc(v, mm, nn));
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
static inline int ceil_div(int a, int b) { return (a + b - 1) / b; }

extern "C" int run_gemm_nt_64x64x32_4w(const void *A, const void *B, void *C,
                                       int M, int N, int K,
                                       int ldA, int ldB, int ldC,
                                       void *stream) {
  using Traits = GemmTraits<64, 64, 32, 4>;
  dim3 grid(ceil_div(N, Traits::kBlockN), ceil_div(M, Traits::kBlockM));
  dim3 block(Traits::kNThreads, 1, 1);
  gemm_nt_kernel<Traits><<<grid, block, 0, (hcStream_t)stream>>>(
      (const Element *)A, (const Element *)B, (Element *)C,
      M, N, K, ldA, ldB, ldC);
  return (int)hcGetLastError();
}

extern "C" int run_gemm_nt_128x128x32_8w(const void *A, const void *B, void *C,
                                         int M, int N, int K,
                                         int ldA, int ldB, int ldC,
                                         void *stream) {
  using Traits = GemmTraits<128, 128, 32, 8>;
  dim3 grid(ceil_div(N, Traits::kBlockN), ceil_div(M, Traits::kBlockM));
  dim3 block(Traits::kNThreads, 1, 1);
  gemm_nt_kernel<Traits><<<grid, block, 0, (hcStream_t)stream>>>(
      (const Element *)A, (const Element *)B, (Element *)C,
      M, N, K, ldA, ldB, ldC);
  return (int)hcGetLastError();
}
