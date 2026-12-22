/******************************************************************************
 * attn_fwd_v1.cpp — minimal FlashAttention forward prototype for mars-hctlass-dsl
 *
 *   O = softmax(Q K^T * scale) V      (fp16 in/out, fp32 accumulate)
 *
 * FA2-class execution model on Mars htcore1000 (no wgmma/TMA/cluster/mbarrier):
 *   - MMA atom: HPCC_16x16x16_F32F16F16F32 (64-lane warp, 16x16x16 wmma)
 *   - TiledMMA: kNWarps warps tiled along M; QK^T and PV reuse one TiledMMA
 *   - Q/K/V staged through shared memory with guarded scalar loads (v1);
 *     V stored transposed in smem ([D, N]) so the PV gemm's B operand is a
 *     plain ColumnMajor view (no transposing copy atom needed)
 *   - P (fp32 scores -> fp16) round-trips through smem to convert the MMA
 *     C-fragment layout into the A-fragment layout (C-frag: row=lane%16,
 *     col=4*(lane/16)+v;  A-frag: row=4*(lane/16)+v, col=lane%16)
 *   - online softmax with 64-lane quad reduction (xor 48/32/16, as in the
 *     proven flash-attention-mars kernel)
 *   - pipeline: single-buffer + __syncthreads (v1; multi-stage is roadmap)
 *
 * Validated against torch SDPA on Mars GPU (see test_attn_v1.py).
 ******************************************************************************/
#include <cute/algorithm/copy.hpp>
#include <cute/algorithm/gemm.hpp>
#include <cute/tensor.hpp>
#include <hctlass/hctlass.h>
#include <hctlass/array.h>
#include <hctlass/numeric_types.h>
#include <hcr/hc_runtime_api.h>
#include <cmath>
#include <cstring>

using namespace cute;

using Element = hctlass::half_t;
using ElementAcc = float;

// ---------------------------------------------------------------------------
// 64-lane warp quad reductions (row stats across the 4 lanes sharing a row).
// HPCC 16x16x16 C-fragment: lane t owns C[row = t%16, col = 4*(t/16)+v],
// so one row lives on lanes {r, r+16, r+32, r+48} -> xor-48/32/16 butterfly.
// ---------------------------------------------------------------------------
__device__ __forceinline__ float quad_max(float x) {
  // FA2-style parallel form: fetch raw partner values first, then combine
  // (a sequential accumulate would double-count after round 2).
  auto x1 = __shfl_xor_sync(~0ull, x, 48);
  auto x2 = __shfl_xor_sync(~0ull, x, 32);
  auto x3 = __shfl_xor_sync(~0ull, x, 16);
  return fmaxf(fmaxf(fmaxf(x, x1), x2), x3);
}
__device__ __forceinline__ float quad_sum(float x) {
  auto x1 = __shfl_xor_sync(~0ull, x, 48);
  auto x2 = __shfl_xor_sync(~0ull, x, 32);
  auto x3 = __shfl_xor_sync(~0ull, x, 16);
  return ((x + x1) + x2) + x3;
}

template <int kBlockM_, int kBlockN_, int kHeadDim_, int kNWarps_, bool kIs_causal_>
struct AttnFwdTraits {
  static constexpr int kBlockM = kBlockM_;
  static constexpr int kBlockN = kBlockN_;
  static constexpr int kHeadDim = kHeadDim_;
  static constexpr int kNWarps = kNWarps_;
  static constexpr bool kIs_causal = kIs_causal_;
  static constexpr int kNThreads = kNWarps_ * 64;

  using MMA_Atom_16x16x16 = MMA_Atom<HPCC_16x16x16_F32F16F16F32>;
  using TiledMma = TiledMMA<MMA_Atom_16x16x16,
                            Layout<Shape<Int<kNWarps_>, _1, _1>>,
                            Layout<Shape<_1, _1, _1>>>;
  using SmemCopyAtom = Copy_Atom<UniversalCopy<uint64_t>, Element>;

  using SmemLayoutQ = decltype(tile_to_shape(
      Layout<Shape<_16, Int<kHeadDim_>>, Stride<Int<kHeadDim_>, _1>>{},
      Shape<Int<kBlockM_>, Int<kHeadDim_>>{}));
  using SmemLayoutK = decltype(tile_to_shape(
      Layout<Shape<_16, Int<kHeadDim_>>, Stride<Int<kHeadDim_>, _1>>{},
      Shape<Int<kBlockN_>, Int<kHeadDim_>>{}));
  using SmemLayoutP = decltype(tile_to_shape(
      Layout<Shape<_16, Int<kBlockN_>>, Stride<Int<kBlockN_>, _1>>{},
      Shape<Int<kBlockM_>, Int<kBlockN_>>{}));
  // V stored transposed: [D, N] row-major (PV B operand = ColumnMajor [K=N, N'=D])
  using SmemLayoutVT = decltype(tile_to_shape(
      Layout<Shape<_16, Int<kBlockN_>>, Stride<Int<kBlockN_>, _1>>{},
      Shape<Int<kHeadDim_>, Int<kBlockN_>>{}));
};

template <typename Traits>
__global__ void __launch_bounds__(Traits::kNThreads)
attn_fwd_kernel(const Element *__restrict__ Q,
                const Element *__restrict__ K,
                const Element *__restrict__ V,
                Element *__restrict__ O,
                int S, int scale_log2_bits, float *__restrict__ dbg,
                float *__restrict__ dbg2) {
  float scale_log2;
  memcpy(&scale_log2, &scale_log2_bits, sizeof(float));
  constexpr int kBlockM = Traits::kBlockM;
  constexpr int kBlockN = Traits::kBlockN;
  constexpr int kHeadDim = Traits::kHeadDim;
  constexpr int kNWarps = Traits::kNWarps;
  constexpr int kNThreads = Traits::kNThreads;
  constexpr bool kIs_causal = Traits::kIs_causal;

  const int tidx = threadIdx.x;
  const int w = tidx / 64;          // warp id (64-lane warps)
  const int t = tidx % 64;          // lane id within warp
  const int m_tile = blockIdx.x;
  const int bh = blockIdx.y;        // batch*head index

  // this lane's C-fragment ownership within a 16x16 atom:
  //   row = 16*(kNWarps*mm + w) + t%16 ;  col = 16*nn + 4*(t/16) + v
  const int row_local = 16 * w + (t % 16);
  const int col_base = 4 * (t / 16);

  __shared__ Element smemQ[kBlockM * kHeadDim];
  __shared__ Element smemK[kBlockN * kHeadDim];
  __shared__ Element smemP[kBlockM * kBlockN];
  __shared__ Element smemVT[kHeadDim * kBlockN];

  using SmemLayoutQ_t = typename Traits::SmemLayoutQ;
  using SmemLayoutK_t = typename Traits::SmemLayoutK;
  using SmemLayoutP_t = typename Traits::SmemLayoutP;
  using SmemLayoutVT_t = typename Traits::SmemLayoutVT;

  Tensor sQ = make_tensor(make_smem_ptr(smemQ), SmemLayoutQ_t{});
  Tensor sK = make_tensor(make_smem_ptr(smemK), SmemLayoutK_t{});
  Tensor sP = make_tensor(make_smem_ptr(smemP), SmemLayoutP_t{});
  Tensor sVT = make_tensor(make_smem_ptr(smemVT), SmemLayoutVT_t{});

  // ---- MMA setup (QK^T and PV share one TiledMMA) ----
  typename Traits::TiledMma tiled_mma;
  auto thr_mma = tiled_mma.get_thread_slice(tidx);
  Tensor tSrQ = thr_mma.partition_fragment_A(sQ);   // (MMA, MMA_M, D/16)
  Tensor tSrK = thr_mma.partition_fragment_B(sK);   // (MMA, MMA_N, D/16)
  Tensor tSrP = thr_mma.partition_fragment_A(sP);   // (MMA, MMA_M, N/16)
  Tensor tOrV = thr_mma.partition_fragment_B(sVT);  // (MMA, D/16, N/16)
  Tensor acc_S = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kBlockN>>{});
  Tensor acc_O = partition_fragment_C(tiled_mma, Shape<Int<kBlockM>, Int<kHeadDim>>{});

  auto smem_tiled_copy_Q = make_tiled_copy_A(typename Traits::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_Q = smem_tiled_copy_Q.get_thread_slice(tidx);
  Tensor tSsQ = smem_thr_copy_Q.partition_S(sQ);
  Tensor tSrQ_view = smem_thr_copy_Q.retile_D(tSrQ);
  auto smem_tiled_copy_K = make_tiled_copy_B(typename Traits::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_K = smem_tiled_copy_K.get_thread_slice(tidx);
  Tensor tSsK = smem_thr_copy_K.partition_S(sK);
  Tensor tSrK_view = smem_thr_copy_K.retile_D(tSrK);
  auto smem_tiled_copy_P = make_tiled_copy_A(typename Traits::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_P = smem_tiled_copy_P.get_thread_slice(tidx);
  Tensor tSsP = smem_thr_copy_P.partition_S(sP);
  Tensor tSrP_view = smem_thr_copy_P.retile_D(tSrP);
  auto smem_tiled_copy_V = make_tiled_copy_B(typename Traits::SmemCopyAtom{}, tiled_mma);
  auto smem_thr_copy_V = smem_tiled_copy_V.get_thread_slice(tidx);
  Tensor tSsV = smem_thr_copy_V.partition_S(sVT);
  Tensor tOrV_view = smem_thr_copy_V.retile_D(tOrV);

  // ---- per-(batch,head) base pointers ----
  const Element *q_base = Q + (long)bh * S * kHeadDim;
  const Element *k_base = K + (long)bh * S * kHeadDim;
  const Element *v_base = V + (long)bh * S * kHeadDim;
  Element *o_base = O + (long)bh * S * kHeadDim;

  const int m_row0 = m_tile * kBlockM;
  if (m_row0 >= S) return;

  // ---- load Q tile (guarded scalar loads; v1 simplicity) ----
  for (int i = tidx; i < kBlockM * kHeadDim; i += kNThreads) {
    const int r = i / kHeadDim, c = i % kHeadDim;
    const int gr = m_row0 + r;
    smemQ[r * kHeadDim + c] = (gr < S) ? q_base[gr * kHeadDim + c] : Element(0.0f);
  }
  __syncthreads();

  // ---- online softmax state (one row per lane: row_local) ----
  float row_max = -INFINITY;
  float row_sum = 0.0f;
  CUTE_UNROLL
  for (int i = 0; i < size(acc_O); ++i) acc_O(i) = 0.0f;

  const int n_blocks = (S + kBlockN - 1) / kBlockN;
  for (int n_block = 0; n_block < n_blocks; ++n_block) {
    const int n_col0 = n_block * kBlockN;

    // ---- load K tile (guarded scalar loads) ----
    for (int i = tidx; i < kBlockN * kHeadDim; i += kNThreads) {
      const int r = i / kHeadDim, c = i % kHeadDim;
      const int gc = n_col0 + r;
      smemK[r * kHeadDim + c] = (gc < S) ? k_base[gc * kHeadDim + c] : Element(0.0f);
    }
    __syncthreads();

    // DEBUG2: after K load — checkpoint smemK[0], smemQ[0]
    if (dbg2 && tidx == 0) {
      const long b2 = (((long)bh * gridDim.x + m_tile) * n_blocks + n_block) * 8;
      dbg2[b2 + 0] = static_cast<float>(smemK[0]);
      dbg2[b2 + 1] = static_cast<float>(smemQ[0]);
    }

    // ---- S = Q K^T ----
    CUTE_UNROLL
    for (int i = 0; i < size(acc_S); ++i) acc_S(i) = 0.0f;
    CUTE_UNROLL
    for (int k = 0; k < size<2>(tSrQ); ++k) {
      cute::copy(smem_tiled_copy_Q, tSsQ(_, _, k), tSrQ_view(_, _, k));
      cute::copy(smem_tiled_copy_K, tSsK(_, _, k), tSrK_view(_, _, k));
      cute::gemm(tiled_mma, tSrQ(_, _, k), tSrK_view(_, _, k), acc_S);
    }
    __syncthreads();  // done reading sK
    // DEBUG2: acc_S(0,0,0) after gemm (lane 0)
    if (dbg2 && tidx == 0) {
      const long b2 = (((long)bh * gridDim.x + m_tile) * n_blocks + n_block) * 8;
      dbg2[b2 + 2] = acc_S(0, 0, 0);
    }

    // ---- causal / seqlen masking ----
    const int gr = m_row0 + row_local;  // this lane's global row
    if (kIs_causal) {
      CUTE_UNROLL
      for (int nn = 0; nn < size<2>(acc_S); ++nn) {
        CUTE_UNROLL
        for (int v = 0; v < size<0>(acc_S); ++v) {
          const int gc = n_col0 + 16 * nn + col_base + v;
          if (gc > gr) acc_S(v, 0, nn) = -INFINITY;
        }
      }
    }
    CUTE_UNROLL
    for (int nn = 0; nn < size<2>(acc_S); ++nn) {
      CUTE_UNROLL
      for (int v = 0; v < size<0>(acc_S); ++v) {
        const int gc = n_col0 + 16 * nn + col_base + v;
        if (gc >= S) acc_S(v, 0, nn) = -INFINITY;
      }
    }

    // ---- online softmax update ----
    float rmax = -INFINITY;
    CUTE_UNROLL
    for (int i = 0; i < size(acc_S); ++i) rmax = fmaxf(rmax, acc_S(i));
    rmax = quad_max(rmax);
    const float m_new = fmaxf(row_max, rmax);

    if (m_new == -INFINITY) {
      // fully masked row-block: P = 0, no state change.
      // Must still zero this lane's sP entries (stale data from previous
      // n_block would otherwise leak into the PV gemm).
      CUTE_UNROLL
      for (int i = 0; i < size(acc_S); ++i) acc_S(i) = 0.0f;
      CUTE_UNROLL
      for (int nn = 0; nn < size<2>(acc_S); ++nn) {
        CUTE_UNROLL
        for (int mm = 0; mm < size<1>(acc_S); ++mm) {
          CUTE_UNROLL
          for (int v = 0; v < size<0>(acc_S); ++v) {
            const int r = 16 * (kNWarps * mm + w) + (t % 16);
            const int c = 16 * nn + col_base + v;
            smemP[r * kBlockN + c] = Element(0.0f);
          }
        }
      }
    } else {
      const float max_scaled = m_new * scale_log2;
      const float rescale = (row_max == -INFINITY) ? 0.0f
                                                   : __builtin_exp2f((row_max - m_new) * scale_log2);
      row_max = m_new;  // carry the running max into the next n_block
      float rsum_local = 0.0f;
      CUTE_UNROLL
      for (int i = 0; i < size(acc_S); ++i) {
        const float p = __builtin_exp2f(acc_S(i) * scale_log2 - max_scaled);
        acc_S(i) = p;
        rsum_local += p;
      }
      const float rsum_quad = quad_sum(rsum_local);
      row_sum = row_sum * rescale + rsum_quad;

      // rescale accumulated O
      CUTE_UNROLL
      for (int i = 0; i < size(acc_O); ++i) acc_O(i) *= rescale;
      // DEBUG: per-row softmax state after this n_block
      // layout: [bh][m_tile][n_block][64 rows] x2 (row_max, row_sum)
      if (dbg && t < 16) {
        const int dbg_row = 16 * w + t;  // TILE-LOCAL row (slot holds 64 rows)
        if (true) {
          const long base =
              (((long)bh * gridDim.x + m_tile) * n_blocks + n_block) * 128;
          dbg[base + 2 * dbg_row] = row_max;
          dbg[base + 2 * dbg_row + 1] = row_sum;
        }
      }
      if (dbg2 && tidx == 0) {
        const long b2 = (((long)bh * gridDim.x + m_tile) * n_blocks + n_block) * 8;
        dbg2[b2 + 3] = 1.0f;  // branch: else (finite m_new)
      }

      // write P (fp16) to smem using the C-fragment mapping
      CUTE_UNROLL
      for (int nn = 0; nn < size<2>(acc_S); ++nn) {
        CUTE_UNROLL
        for (int mm = 0; mm < size<1>(acc_S); ++mm) {
          CUTE_UNROLL
          for (int v = 0; v < size<0>(acc_S); ++v) {
            const int r = 16 * (kNWarps * mm + w) + (t % 16);
            const int c = 16 * nn + col_base + v;
            smemP[r * kBlockN + c] = static_cast<Element>(acc_S(v, mm, nn));
          }
        }
      }
    }

    // ---- load V tile transposed into smemVT [D, N] (guarded scalar) ----
    for (int i = tidx; i < kHeadDim * kBlockN; i += kNThreads) {
      const int d = i / kBlockN, n = i % kBlockN;
      const int gc = n_col0 + n;
      smemVT[d * kBlockN + n] = (gc < S) ? v_base[gc * kHeadDim + d] : Element(0.0f);
    }
    __syncthreads();  // sP + sVT ready
    if (dbg2 && tidx == 0) {
      const long b2 = (((long)bh * gridDim.x + m_tile) * n_blocks + n_block) * 8;
      dbg2[b2 + 4] = static_cast<float>(smemP[0]);
      dbg2[b2 + 5] = static_cast<float>(smemVT[0]);
    }

    // ---- O += P V ----
    CUTE_UNROLL
    for (int k = 0; k < size<2>(tSrP); ++k) {
      cute::copy(smem_tiled_copy_P, tSsP(_, _, k), tSrP_view(_, _, k));
      cute::copy(smem_tiled_copy_V, tSsV(_, _, k), tOrV_view(_, _, k));
      cute::gemm(tiled_mma, tSrP(_, _, k), tOrV_view(_, _, k), acc_O);
    }
    __syncthreads();  // done reading sP / sVT
  }

  // ---- epilogue: normalize by row_sum, write O (fp16) ----
  // row_sum is per-lane (its row_local); each lane divides its 16 O values.
  const float inv_sum = (row_sum > 0.0f) ? (1.0f / row_sum) : 0.0f;
  CUTE_UNROLL
  for (int nn = 0; nn < size<2>(acc_O); ++nn) {
    CUTE_UNROLL
    for (int mm = 0; mm < size<1>(acc_O); ++mm) {
      CUTE_UNROLL
      for (int v = 0; v < size<0>(acc_O); ++v) {
        const int r = 16 * (kNWarps * mm + w) + (t % 16);
        const int c = 16 * nn + col_base + v;
        const int gr2 = m_row0 + r;
        if (gr2 < S && c < kHeadDim) {
          o_base[gr2 * kHeadDim + c] =
              static_cast<Element>(acc_O(v, mm, nn) * inv_sum);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
static inline int ceil_div_host(int a, int b) { return (a + b - 1) / b; }

template <typename Traits>
static int launch_attn(const void *Q, const void *K, const void *V, void *O,
                       int S, int BH, float scale_log2, void *stream,
                       float *dbg, float *dbg2) {
  int scale_bits;
  memcpy(&scale_bits, &scale_log2, sizeof(float));
  dim3 grid(ceil_div_host(S, Traits::kBlockM), BH);
  dim3 block(Traits::kNThreads, 1, 1);
  attn_fwd_kernel<Traits><<<grid, block, 0, (hcStream_t)stream>>>(
      (const Element *)Q, (const Element *)K, (const Element *)V, (Element *)O,
      S, scale_bits, dbg, dbg2);
  return (int)hcGetLastError();
}

extern "C" int run_attn_fwd_64x64_d64_4w(const void *Q, const void *K, const void *V,
                                         void *O, int S, int BH,
                                         float scale_log2, void *stream,
                                         void *dbg, void *dbg2) {
  return launch_attn<AttnFwdTraits<64, 64, 64, 4, false>>(Q, K, V, O, S, BH, scale_log2, stream, (float *)dbg, (float *)dbg2);
}

extern "C" int run_attn_fwd_64x64_d64_4w_causal(const void *Q, const void *K, const void *V,
                                                void *O, int S, int BH,
                                                float scale_log2, void *stream,
                                                void *dbg, void *dbg2) {
  return launch_attn<AttnFwdTraits<64, 64, 64, 4, true>>(Q, K, V, O, S, BH, scale_log2, stream, (float *)dbg, (float *)dbg2);
}
