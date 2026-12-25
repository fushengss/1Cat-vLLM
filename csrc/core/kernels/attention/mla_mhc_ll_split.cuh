// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-vLLM 2.3.0 — L2 Attention: Zero-Grid-Barrier NVLink LL AllReduce
// (+ Optional W2 Split-Group-4 Reduce & Shared Expert Fold) + FP32 mHC
// Expand/Collapse + Split-80 Projection (H=5120, M<=64, TP2/TP4/TP8).
//
// Every CTA `h_split` (0..79) owns an independent parity slot and disjoint
// NVLink sub-channel with ZERO cross-CTA spin-wait barrier, preventing
// priority-inversion deadlocks against concurrent high-priority PP IB NCCL
// streams or Mini-PD SM partitions on SM70.
// STRICT HYGIENE: Zero Torch / Python / getenv, lmem == 0 on SM70.
#pragma once

#include "comm/nvlink_comm_common.cuh"
#include "mla_common.cuh"
#include "mla_mhc_ll_fused.cuh"

namespace onecat::mla_detail {

template <int WORLD_SIZE, bool BlockOutFp32, bool FuseW2Sg4, bool FinalOnly,
          bool Owner3Hop = false>
__global__ __launch_bounds__(256, 2) void v41_ll_ar_mhc_transition_h5120_kernel(
    const onecat::comm::P2PDevTable* __restrict__ tbl, int self,
    const void* __restrict__ prev_block_out,
    const float* __restrict__ prev_w2_sg4_fp32,
    const __half* __restrict__ prev_shared_fp16,
    float* __restrict__ hidden_inout_fp32, const float* __restrict__ post_fp32,
    const float* __restrict__ comb_fp32,
    const float* __restrict__ collapse_pre_fp32,
    float* __restrict__ collapse_cbuf_fp32,
    const __half* __restrict__ next_fn_fp16,
    float* __restrict__ partials_fp32, int32_t num_tokens) {
  static_assert(WORLD_SIZE == 2 || WORLD_SIZE == 4 || WORLD_SIZE == 8);
  static_assert(!FuseW2Sg4 || BlockOutFp32);
  static_assert(!Owner3Hop || WORLD_SIZE == 8);
  using namespace onecat::comm;
  __shared__ float4 s_x[FinalOnly ? 1 : 16][FinalOnly ? 1 : 4]
                       [FinalOnly ? 1 : 16];

  constexpr size_t kChanU4 = kLlArMaxBytes >> 4;
  constexpr int64_t H = 5120;
  constexpr int64_t H4 = 1280;
  constexpr int64_t H_FP16_U4 = 640;

  const int32_t h_split = static_cast<int32_t>(blockIdx.x);  // 0..79
  const int32_t tid = static_cast<int32_t>(threadIdx.x);
  const int32_t warp = tid >> 5;
  const int32_t lane = tid & 31;
  const int32_t half_w = lane >> 4;  // 0 or 1
  const int32_t sub = lane & 15;     // 0..15
  const int32_t m_loc = (warp << 1) + half_w;
  const int32_t col_base4 = h_split * 16;
  const int32_t idx4 = col_base4 + sub;
  const int32_t col_u4_fp16 = h_split * 8;

  const uint32_t parity = ld_global_cv_u32(tbl->ll_ar_counter + h_split) & 1u;
  uint4* const mine = tbl->ll_ar_buf[parity][self];
  const uint4 kEmpty =
      make_uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);

  const int island = self >> 2;
  const int local = self & 3;
  const int ib0 = island << 2;
  const int br = self ^ 4;
  const int owner_local = (WORLD_SIZE == 8) ? bridge8_owner_local(h_split) : 0;
  const int owner_rank = ib0 | owner_local;
  const bool is_owner = (local == owner_local);

  const int p1 = (WORLD_SIZE == 2) ? (self ^ 1)
                                   : ((WORLD_SIZE == 4) ? ((self + 1) & 3)
                                                        : ((local + 1) & 3));
  const int p2 = (WORLD_SIZE == 4) ? ((self + 2) & 3)
                                   : ((WORLD_SIZE == 8) ? ((local + 2) & 3) : 0);
  const int p3 = (WORLD_SIZE == 4) ? ((self + 3) & 3)
                                   : ((WORLD_SIZE == 8) ? ((local + 3) & 3) : 0);
  const size_t blk_off = static_cast<size_t>(h_split) * kLlArBlockStrideU4;
  uint4* const tx1 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p1] +
             static_cast<size_t>(local) * kChanU4)
          : (tbl->ll_ar_buf[parity][p1] + static_cast<size_t>(self) * kChanU4);
  uint4* const tx2 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p2] +
             static_cast<size_t>(local) * kChanU4)
          : ((WORLD_SIZE == 4) ? (tbl->ll_ar_buf[parity][p2] +
                                  static_cast<size_t>(self) * kChanU4)
                               : nullptr);
  uint4* const tx3 =
      (WORLD_SIZE == 8)
          ? (tbl->ll_ar_buf[parity][ib0 | p3] +
             static_cast<size_t>(local) * kChanU4)
          : ((WORLD_SIZE == 4) ? (tbl->ll_ar_buf[parity][p3] +
                                  static_cast<size_t>(self) * kChanU4)
                               : nullptr);
  const int my_id = (WORLD_SIZE == 8) ? local : self;

  auto load_own_v = [&](int32_t tok) -> uint4 {
    if constexpr (FuseW2Sg4) {
      const size_t stride4 = static_cast<size_t>(num_tokens) * H4;
      const size_t base4 = static_cast<size_t>(tok) * H4 + idx4;
      const float4* const p4 =
          reinterpret_cast<const float4*>(prev_w2_sg4_fp32);
      float4 acc = __ldg(p4 + base4);
      const float4 v1 = __ldg(p4 + stride4 + base4);
      const float4 v2 = __ldg(p4 + 2u * stride4 + base4);
      const float4 v3 = __ldg(p4 + 3u * stride4 + base4);
      acc.x = ((acc.x + v1.x) + v2.x) + v3.x;
      acc.y = ((acc.y + v1.y) + v2.y) + v3.y;
      acc.z = ((acc.z + v1.z) + v2.z) + v3.z;
      acc.w = ((acc.w + v1.w) + v2.w) + v3.w;
      if (prev_shared_fp16 != nullptr) {
        const uint2 sh =
            __ldg(reinterpret_cast<const uint2*>(prev_shared_fp16) + base4);
        const float2 sa = __half22float2(u32_to_half2(sh.x));
        const float2 sb = __half22float2(u32_to_half2(sh.y));
        acc.x += sa.x;
        acc.y += sa.y;
        acc.z += sb.x;
        acc.w += sb.y;
      }
      const uint4 raw =
          make_uint4(__float_as_uint(acc.x), __float_as_uint(acc.y),
                     __float_as_uint(acc.z), __float_as_uint(acc.w));
      return ll_ar_escape_u4<false>(raw);
    } else if constexpr (BlockOutFp32) {
      const uint4* const in_u4 = reinterpret_cast<const uint4*>(prev_block_out);
      return ll_ar_escape_u4<false>(
          in_u4[static_cast<int64_t>(tok) * H4 + idx4]);
    } else {
      const uint4* const in_u4 = reinterpret_cast<const uint4*>(prev_block_out);
      return ll_ar_escape_u4<true>(
          in_u4[static_cast<int64_t>(tok) * H_FP16_U4 + col_u4_fp16 + sub]);
    }
  };

  auto push_hop1 = [&](size_t loc, uint4 v) {
    if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
      if (!is_owner) {
        st_volatile_v4_u32(
            tbl->ll_ar_buf[parity][owner_rank] +
                static_cast<size_t>(local) * kChanU4 + loc,
            v);
      }
    } else if constexpr (WORLD_SIZE == 8) {
      st_volatile_v4_u32(tbl->ll_ar_buf[parity][br] + 4u * kChanU4 + loc, v);
    } else {
      st_volatile_v4_u32(tx1 + loc, v);
      if constexpr (WORLD_SIZE == 4) {
        st_volatile_v4_u32(tx2 + loc, v);
        st_volatile_v4_u32(tx3 + loc, v);
      }
    }
  };

  // Phase 1: Load/reduce tile-0 partial ONCE in registers and push Hop 1 at t=0.
  uint4 own_v0 = make_uint4(0u, 0u, 0u, 0u);
  if (m_loc < num_tokens && (BlockOutFp32 || sub < 8)) {
    const size_t loc0 =
        blk_off + static_cast<size_t>(m_loc) * (BlockOutFp32 ? 16u : 8u) + sub;
    own_v0 = load_own_v(m_loc);
    push_hop1(loc0, own_v0);
    if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
      if (is_owner) {
        own_v0 = v41_bridge8_owner_hop1_to_hop2<!BlockOutFp32>(
            tbl, mine, parity, local, br, p1, p2, p3, own_v0, loc0);
      }
    }
  }

  // Phase 2: Overlapped behind tile-0 NVLink RTT — hoist next_fn_fp16 ONCE!
  const int32_t s0 = half_w;
  const int32_t s1 = s0 + 2;
  const int32_t c0 = warp * 3;
  uint2 wu0_0{}, wu1_0{}, wu0_1{}, wu1_1{}, wu0_2{}, wu1_2{};
  if constexpr (!FinalOnly) {
    const uint2* const w_row0 = reinterpret_cast<const uint2*>(
        next_fn_fp16 + static_cast<int64_t>(c0) * 20480);
    const uint2* const w_row1 = reinterpret_cast<const uint2*>(
        next_fn_fp16 + static_cast<int64_t>(c0 + 1) * 20480);
    const uint2* const w_row2 = reinterpret_cast<const uint2*>(
        next_fn_fp16 + static_cast<int64_t>(c0 + 2) * 20480);
    const int64_t w_off0 = static_cast<int64_t>(s0) * H4 + idx4;
    const int64_t w_off1 = static_cast<int64_t>(s1) * H4 + idx4;
    wu0_0 = __ldcs(w_row0 + w_off0);
    wu1_0 = __ldcs(w_row0 + w_off1);
    wu0_1 = __ldcs(w_row1 + w_off0);
    wu1_1 = __ldcs(w_row1 + w_off1);
    wu0_2 = __ldcs(w_row2 + w_off0);
    wu1_2 = __ldcs(w_row2 + w_off1);
  }

  auto comb_mix = [](float4 a0, float4 a1, float4 a2, float4 a3, float k0,
                     float k1, float k2, float k3) -> float4 {
    return make_float4(
        fmaf(k3, a3.x, fmaf(k2, a2.x, fmaf(k1, a1.x, k0 * a0.x))),
        fmaf(k3, a3.y, fmaf(k2, a2.y, fmaf(k1, a1.y, k0 * a0.y))),
        fmaf(k3, a3.z, fmaf(k2, a2.z, fmaf(k1, a1.z, k0 * a0.z))),
        fmaf(k3, a3.w, fmaf(k2, a2.w, fmaf(k1, a1.w, k0 * a0.w))));
  };

  // Phase 3: Pipelined 16-token tiles (2 tokens/warp, zero cross-CTA barrier).
  for (int32_t tok_base = 0; tok_base < num_tokens; tok_base += 16) {
    const int32_t bm = min(16, num_tokens - tok_base);
    if ((warp << 1) < bm) {
      const int32_t tok = tok_base + m_loc;
      const bool tok_ok = (tok < num_tokens);
      const size_t loc =
          blk_off + static_cast<size_t>(tok) * (BlockOutFp32 ? 16u : 8u) + sub;
      float xsq = 0.0f;
      float csq = 0.0f;

      uint4 own_v = own_v0;
      if (tok_base > 0 && tok_ok && (BlockOutFp32 || sub < 8)) {
        own_v = load_own_v(tok);
        push_hop1(loc, own_v);
        if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
          if (is_owner) {
            own_v = v41_bridge8_owner_hop1_to_hop2<!BlockOutFp32>(
                tbl, mine, parity, local, br, p1, p2, p3, own_v, loc);
          }
        }
      }
      if constexpr (WORLD_SIZE == 8 && !Owner3Hop) {
        if (tok_ok && (BlockOutFp32 || sub < 8)) {
          const uint4 peer_br =
              ll_ar_poll_peer<!BlockOutFp32>(mine + 4u * kChanU4 + loc);
          st_volatile_v4_u32(mine + 4u * kChanU4 + loc, kEmpty);
          const uint4 pair_sum =
              (island == 0) ? ll_ar_sum2<!BlockOutFp32>(own_v, peer_br)
                            : ll_ar_sum2<!BlockOutFp32>(peer_br, own_v);
          own_v = ll_ar_escape_u4<!BlockOutFp32>(pair_sum);
          st_volatile_v4_u32(tx1 + loc, own_v);
          st_volatile_v4_u32(tx2 + loc, own_v);
          st_volatile_v4_u32(tx3 + loc, own_v);
        }
      }

      float4* b0 = nullptr;
      float4 m0{}, m1{}, m2{}, m3{};
      if (tok_ok) {
        b0 = reinterpret_cast<float4*>(
            hidden_inout_fp32 + static_cast<int64_t>(tok) * 4 * H);
        const float4 r0 = b0[idx4];
        const float4 r1 = b0[H4 + idx4];
        const float4 r2 = b0[2 * H4 + idx4];
        const float4 r3 = b0[3 * H4 + idx4];
        const float* const cm = comb_fp32 + static_cast<int64_t>(tok) * 16;
        m0 = comb_mix(r0, r1, r2, r3, __ldg(cm + 0), __ldg(cm + 4),
                      __ldg(cm + 8), __ldg(cm + 12));
        m1 = comb_mix(r0, r1, r2, r3, __ldg(cm + 1), __ldg(cm + 5),
                      __ldg(cm + 9), __ldg(cm + 13));
        m2 = comb_mix(r0, r1, r2, r3, __ldg(cm + 2), __ldg(cm + 6),
                      __ldg(cm + 10), __ldg(cm + 14));
        m3 = comb_mix(r0, r1, r2, r3, __ldg(cm + 3), __ldg(cm + 7),
                      __ldg(cm + 11), __ldg(cm + 15));
      }

      float4 xv{};
      if constexpr (BlockOutFp32) {
        if (tok_ok) {
          uint4 sum_u4;
          if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
            sum_u4 = v41_bridge8_finish<false>(tbl, mine, parity, island, ib0,
                                               p1, p2, p3, is_owner, own_v,
                                               loc);
          } else if constexpr (WORLD_SIZE == 2) {
            const uint4 v0 =
                (self == 0) ? own_v : ll_ar_poll_peer<false>(mine + loc);
            const uint4 v1 =
                (self == 1) ? own_v : ll_ar_poll_peer<false>(mine + kChanU4 + loc);
            sum_u4 = ll_ar_sum2<false>(v0, v1);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                               kEmpty);
          } else {
            const uint4 v0 =
                (my_id == 0) ? own_v : ll_ar_poll_peer<false>(mine + loc);
            const uint4 v1 = (my_id == 1)
                                 ? own_v
                                 : ll_ar_poll_peer<false>(mine + kChanU4 + loc);
            const uint4 v2 =
                (my_id == 2) ? own_v
                             : ll_ar_poll_peer<false>(mine + 2u * kChanU4 + loc);
            const uint4 v3 =
                (my_id == 3) ? own_v
                             : ll_ar_poll_peer<false>(mine + 3u * kChanU4 + loc);
            sum_u4 = ll_ar_sum4<false>(v0, v1, v2, v3);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                               kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc,
                               kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc,
                               kEmpty);
          }
          xv = make_float4(__uint_as_float(sum_u4.x), __uint_as_float(sum_u4.y),
                           __uint_as_float(sum_u4.z),
                           __uint_as_float(sum_u4.w));
        }
      } else {
        uint32_t sx0 = 0u, sx1 = 0u, sx2 = 0u, sx3 = 0u;
        if (tok_ok && sub < 8) {
          uint4 sum_u4;
          if constexpr (WORLD_SIZE == 8 && Owner3Hop) {
            sum_u4 = v41_bridge8_finish<true>(tbl, mine, parity, island, ib0,
                                              p1, p2, p3, is_owner, own_v, loc);
          } else if constexpr (WORLD_SIZE == 2) {
            const uint4 v0 =
                (self == 0) ? own_v : ll_ar_poll_peer<true>(mine + loc);
            const uint4 v1 =
                (self == 1) ? own_v : ll_ar_poll_peer<true>(mine + kChanU4 + loc);
            sum_u4 = ll_ar_sum2<true>(v0, v1);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                               kEmpty);
          } else {
            const uint4 v0 =
                (my_id == 0) ? own_v : ll_ar_poll_peer<true>(mine + loc);
            const uint4 v1 = (my_id == 1)
                                 ? own_v
                                 : ll_ar_poll_peer<true>(mine + kChanU4 + loc);
            const uint4 v2 =
                (my_id == 2) ? own_v
                             : ll_ar_poll_peer<true>(mine + 2u * kChanU4 + loc);
            const uint4 v3 =
                (my_id == 3) ? own_v
                             : ll_ar_poll_peer<true>(mine + 3u * kChanU4 + loc);
            sum_u4 = ll_ar_sum4<true>(v0, v1, v2, v3);
            st_volatile_v4_u32(mine + static_cast<size_t>(p1) * kChanU4 + loc,
                               kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p2) * kChanU4 + loc,
                               kEmpty);
            st_volatile_v4_u32(mine + static_cast<size_t>(p3) * kChanU4 + loc,
                               kEmpty);
          }
          sx0 = sum_u4.x;
          sx1 = sum_u4.y;
          sx2 = sum_u4.z;
          sx3 = sum_u4.w;
        }
        const int src_l = (half_w << 4) | (sub >> 1);
        const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, sx0, src_l);
        const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, sx1, src_l);
        const uint32_t b0_u = __shfl_sync(0xFFFFFFFFu, sx2, src_l);
        const uint32_t b1_u = __shfl_sync(0xFFFFFFFFu, sx3, src_l);
        if (tok_ok) {
          const uint32_t h0 = (sub & 1) ? b0_u : a0;
          const uint32_t h1 = (sub & 1) ? b1_u : a1;
          const float2 xa = __half22float2(u32_to_half2(h0));
          const float2 xb = __half22float2(u32_to_half2(h1));
          xv = make_float4(xa.x, xa.y, xb.x, xb.y);
        }
      }

      if (tok_ok) {
        const float* const pv = post_fp32 + static_cast<int64_t>(tok) * 4;
        const float* const cp =
            collapse_pre_fp32 + static_cast<int64_t>(tok) * 4;
        const float p0 = __ldg(pv + 0), p1_w = __ldg(pv + 1),
                    p2_w = __ldg(pv + 2), p3_w = __ldg(pv + 3);
        const float cp0 = __ldg(cp + 0), cp1 = __ldg(cp + 1),
                    cp2 = __ldg(cp + 2), cp3 = __ldg(cp + 3);
        const float4 n0 = make_float4(fmaf(p0, xv.x, m0.x), fmaf(p0, xv.y, m0.y),
                                      fmaf(p0, xv.z, m0.z), fmaf(p0, xv.w, m0.w));
        const float4 n1 = make_float4(fmaf(p1_w, xv.x, m1.x), fmaf(p1_w, xv.y, m1.y),
                                      fmaf(p1_w, xv.z, m1.z), fmaf(p1_w, xv.w, m1.w));
        const float4 n2 = make_float4(fmaf(p2_w, xv.x, m2.x), fmaf(p2_w, xv.y, m2.y),
                                      fmaf(p2_w, xv.z, m2.z), fmaf(p2_w, xv.w, m2.w));
        const float4 n3 = make_float4(fmaf(p3_w, xv.x, m3.x), fmaf(p3_w, xv.y, m3.y),
                                      fmaf(p3_w, xv.z, m3.z), fmaf(p3_w, xv.w, m3.w));
        b0[idx4] = n0;
        b0[H4 + idx4] = n1;
        b0[2 * H4 + idx4] = n2;
        b0[3 * H4 + idx4] = n3;
        if constexpr (!FinalOnly) {
          s_x[m_loc][0][sub] = n0;
          s_x[m_loc][1][sub] = n1;
          s_x[m_loc][2][sub] = n2;
          s_x[m_loc][3][sub] = n3;
        }
        const float4 cv = make_float4(
            fmaf(cp3, n3.x, fmaf(cp2, n2.x, fmaf(cp1, n1.x, cp0 * n0.x))),
            fmaf(cp3, n3.y, fmaf(cp2, n2.y, fmaf(cp1, n1.y, cp0 * n0.y))),
            fmaf(cp3, n3.z, fmaf(cp2, n2.z, fmaf(cp1, n1.z, cp0 * n0.z))),
            fmaf(cp3, n3.w, fmaf(cp2, n2.w, fmaf(cp1, n1.w, cp0 * n0.w))));
        reinterpret_cast<float4*>(
            collapse_cbuf_fp32 + static_cast<int64_t>(tok) * H)[idx4] = cv;
        csq = fmaf(cv.x, cv.x, fmaf(cv.y, cv.y, fmaf(cv.z, cv.z, cv.w * cv.w)));
        if constexpr (!FinalOnly) {
          xsq = fmaf(n0.x, n0.x, fmaf(n0.y, n0.y, fmaf(n0.z, n0.z, n0.w * n0.w)));
          xsq = fmaf(n1.x, n1.x, fmaf(n1.y, n1.y, fmaf(n1.z, n1.z, fmaf(n1.w, n1.w, xsq))));
          xsq = fmaf(n2.x, n2.x, fmaf(n2.y, n2.y, fmaf(n2.z, n2.z, fmaf(n2.w, n2.w, xsq))));
          xsq = fmaf(n3.x, n3.x, fmaf(n3.y, n3.y, fmaf(n3.z, n3.z, fmaf(n3.w, n3.w, xsq))));
        }
      }
#pragma unroll
      for (int mask = 8; mask > 0; mask >>= 1) {
        if constexpr (!FinalOnly) {
          xsq += __shfl_xor_sync(0xFFFFFFFFu, xsq, mask);
        }
        csq += __shfl_xor_sync(0xFFFFFFFFu, csq, mask);
      }
      if (tok_ok && sub == 0) {
        if constexpr (!FinalOnly) {
          partials_fp32[(static_cast<int64_t>(tok) * 26 + 24) * 80 + h_split] = xsq;
        }
        partials_fp32[(static_cast<int64_t>(tok) * 26 + 25) * 80 + h_split] = csq;
      }
    }
    if constexpr (!FinalOnly) {
      __syncthreads();
      auto dot_hoisted = [&](int32_t c_idx, uint2 wu0, uint2 wu1) {
        const float2 wa0 = __half22float2(u32_to_half2(wu0.x));
        const float2 wb0 = __half22float2(u32_to_half2(wu0.y));
        const float2 wa1 = __half22float2(u32_to_half2(wu1.x));
        const float2 wb1 = __half22float2(u32_to_half2(wu1.y));
        for (int32_t m = 0; m < bm; ++m) {
          const float4 xv0 = s_x[m][s0][sub];
          const float4 xv1 = s_x[m][s1][sub];
          float d = fmaf(xv0.x, wa0.x, fmaf(xv0.y, wa0.y, fmaf(xv0.z, wb0.x, xv0.w * wb0.y)));
          d = fmaf(xv1.x, wa1.x, fmaf(xv1.y, wa1.y, fmaf(xv1.z, wb1.x, fmaf(xv1.w, wb1.y, d))));
#pragma unroll
          for (int mask = 16; mask > 0; mask >>= 1) {
            d += __shfl_xor_sync(0xFFFFFFFFu, d, mask);
          }
          if (lane == 0) {
            partials_fp32[(static_cast<int64_t>(tok_base + m) * 26 + c_idx) * 80 + h_split] = d;
          }
        }
      };
      dot_hoisted(c0, wu0_0, wu1_0);
      dot_hoisted(c0 + 1, wu0_1, wu1_1);
      dot_hoisted(c0 + 2, wu0_2, wu1_2);
      if (tok_base + 16 < num_tokens) {
        __syncthreads();
      }
    }
  }

  __syncthreads();
  if (tid == 0) {
    tbl->ll_ar_counter[h_split] = parity ^ 1u;
  }
}

template <int W>
inline void preload_v41_ll_ar_mhc_split_world() {
  cudaFuncAttributes attr{};
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<W, true, false, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<W, false, false, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<W, true, true, false, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<W, true, false, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<W, false, false, true, false>);
  (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<W, true, true, true, false>);
  if constexpr (W == 8) {
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<8, true, false, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<8, false, false, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<8, true, true, false, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<8, true, false, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<8, false, false, true, true>);
    (void)cudaFuncGetAttributes(&attr, v41_ll_ar_mhc_transition_h5120_kernel<8, true, true, true, true>);
  }
}

inline void preload_v41_ll_ar_mhc_split_phase1() {
  preload_v41_ll_ar_mhc_split_world<2>();
  preload_v41_ll_ar_mhc_split_world<4>();
  preload_v41_ll_ar_mhc_split_world<8>();
}

template <bool FuseW2Sg4>
inline OnecatStatus launch_v41_ll_ar_mhc_split_phase1(
    const onecat::comm::P2PDevTable* tbl, int self, int world_size,
    const OnecatHcTransitionDesc* desc, const float* prev_w2_sg4_fp32,
    const void* prev_shared_fp16, cudaStream_t cu_stream) {
  const bool final_only = (desc->next_fn_weight_fp16 == nullptr);
  const bool use_3hop = (world_size == 8) && (desc->num_tokens >= 5);
  auto launch_p1 = [&]<int W, bool F32, bool Final, bool O3H>() {
    v41_ll_ar_mhc_transition_h5120_kernel<W, F32, FuseW2Sg4, Final, O3H>
        <<<onecat::comm::kLlArBlocks, onecat::comm::kLlArThreads, 0,
           cu_stream>>>(
            tbl, self, desc->prev_block_out, prev_w2_sg4_fp32,
            static_cast<const __half*>(prev_shared_fp16),
            desc->hidden_inout_fp32, desc->prev_post_fp32, desc->prev_comb_fp32,
            desc->collapse_pre_fp32, desc->collapse_cbuf_fp32,
            static_cast<const __half*>(desc->next_fn_weight_fp16),
            desc->ws_mixes_fp32, desc->num_tokens);
  };
  auto go_final = [&]<int W, bool F32, bool Final>() {
    if constexpr (W == 8) {
      if (use_3hop) {
        launch_p1.template operator()<8, F32, Final, true>();
        return;
      }
    }
    launch_p1.template operator()<W, F32, Final, false>();
  };
  auto go = [&]<int W, bool F32>() {
    if (final_only) {
      go_final.template operator()<W, F32, true>();
    } else {
      go_final.template operator()<W, F32, false>();
    }
  };
  if constexpr (FuseW2Sg4) {
    if (world_size == 8) {
      go.template operator()<8, true>();
    } else if (world_size == 4) {
      go.template operator()<4, true>();
    } else {
      go.template operator()<2, true>();
    }
  } else if (world_size == 8) {
    if (desc->prev_block_out_fp32) {
      go.template operator()<8, true>();
    } else {
      go.template operator()<8, false>();
    }
  } else if (world_size == 4) {
    if (desc->prev_block_out_fp32) {
      go.template operator()<4, true>();
    } else {
      go.template operator()<4, false>();
    }
  } else if (desc->prev_block_out_fp32) {
    go.template operator()<2, true>();
  } else {
    go.template operator()<2, false>();
  }
  return onecat::detail::check_cuda(
      cudaGetLastError(),
      FuseW2Sg4 ? "onecat_comm_ll_ar_mhc_w2_sg4_transition_fp32(ll_ar_proj80)"
                : "onecat_comm_ll_ar_mhc_transition_fp32(ll_ar_proj80)");
}

}  // namespace onecat::mla_detail
