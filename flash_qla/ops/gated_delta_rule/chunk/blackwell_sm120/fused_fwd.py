# Copyright (c) 2026 The Qwen team, Alibaba Group.
# Licensed under The MIT License [see LICENSE for details]

import torch
import tilelang
import tilelang.language as T

from flash_qla.utils import prepare_chunk_offsets


MULTI_PROCESSOR_COUNT = torch.cuda.get_device_properties().multi_processor_count

# Relative single-wave per-CTA runtime weights for block_DV in (128, 64, 32),
# used to minimize wave-quantized runtime without inspecting device cu_seqlens.
_DV_WAVE_COST = (
    (128, 3.00),
    (64, 1.61),
    (32, 1.00),
)


def _select_block_dv(num_seq_heads: int, dv: int) -> int:
    best_dv = 128
    best_score = float("inf")
    for cand_dv, weight in _DV_WAVE_COST:
        if dv % cand_dv != 0:
            continue
        num_ctas = num_seq_heads * (dv // cand_dv)
        waves = tilelang.cdiv(num_ctas, MULTI_PROCESSOR_COUNT)
        score = waves * weight
        if score < best_score:
            best_score = score
            best_dv = cand_dv
    return best_dv


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_ENABLE_FAST_MATH: True,
    },
)
def tilelang_fused_chunk_gdr_fwd(
    H,
    Hg,
    DK,
    DV,
    chunk_size,
    scale,
    accum_dtype,
    qkva_dtype,
    g_dtype,
    b_dtype,
    h0_dtype,
    ht_dtype,
    h_dtype,
    o_dtype,
    seqlen_dtype,
    use_initial_state,
    store_final_state,
    store_h,
    store_o,
    is_varlen,
    is_cp,
    state_v_first,
    block_DV=128,
):
    batch_size = T.dynamic("batch_size")
    num_tokens = T.dynamic("num_tokens")
    num_chunks = T.dynamic("num_chunks")
    raw_batch_size = T.dynamic("raw_batch_size")
    block_S = chunk_size
    half_DV = block_DV // 2
    LOG2E = 1.4426950408889634

    if is_varlen:
        q_shape = (1, num_tokens, Hg, DK)
        k_shape = (1, num_tokens, Hg, DK)
        v_shape = (1, num_tokens, H, DV)
        o_shape = (1, num_tokens, H, DV)
        a_shape = (1, num_tokens, H, chunk_size)
        g_shape = (1, num_tokens, H)
        b_shape = (1, num_tokens, H)
        h_shape = (
            (1, num_chunks, H, DV, DK)
            if state_v_first
            else (1, num_chunks, H, DK, DV)
        )
    else:
        q_shape = (batch_size, num_tokens, Hg, DK)
        k_shape = (batch_size, num_tokens, Hg, DK)
        v_shape = (batch_size, num_tokens, H, DV)
        o_shape = (batch_size, num_tokens, H, DV)
        a_shape = (batch_size, num_tokens, H, chunk_size)
        g_shape = (batch_size, num_tokens, H)
        b_shape = (batch_size, num_tokens, H)
        h_shape = (
            (batch_size, num_chunks, H, DV, DK)
            if state_v_first
            else (batch_size, num_chunks, H, DK, DV)
        )
    h0_shape = (
        (batch_size, H, DV, DK)
        if state_v_first
        else (batch_size, H, DK, DV)
    )
    ht_shape = (
        (raw_batch_size, H, DV, DK)
        if state_v_first
        else (raw_batch_size, H, DK, DV)
    )

    @T.prim_func
    def tilelang_fused_chunk_gdr_fwd_kernel(
        q: T.Tensor(q_shape, dtype=qkva_dtype),
        k: T.Tensor(k_shape, dtype=qkva_dtype),
        v: T.Tensor(v_shape, dtype=qkva_dtype),
        a: T.Tensor(a_shape, dtype=qkva_dtype),
        g: T.Tensor(g_shape, dtype=g_dtype),
        b: T.Tensor(b_shape, dtype=b_dtype),
        h0: T.Tensor(h0_shape, dtype=h0_dtype),
        cu_seqlens: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        chunk_offsets: T.Tensor([batch_size + 1], dtype=seqlen_dtype),
        cp_seq_map: T.Tensor([batch_size], dtype=seqlen_dtype),
        raw_cu_seqlens: T.Tensor([raw_batch_size + 1], dtype=seqlen_dtype),
        o: T.Tensor(o_shape, dtype=o_dtype),
        h: T.Tensor(h_shape, dtype=h_dtype),
        ht: T.Tensor(ht_shape, dtype=ht_dtype),
    ):
        # 3-warpgroup (384-thread) split-DV warp-specialized kernel for SM120:
        #   - WG0 (tx in [0, 128)):   owns V[0 : half_DV], precomputes 1D decay
        #                             factors and Ag = G * A * b, and runs its
        #                             independent recurrence + output path.
        #   - WG1 (tx in [128, 256)): owns V[half_DV : block_DV], computes
        #                             P = Q @ K^T and Pg = scale * G * P while
        #                             overlapping Tensor Core GEMMs with WG0's
        #                             non-Tensor work.
        #   - WG2 (tx in [256, 384)): 3 producer warps (2-stage async TMA loads
        #                             of Q, K, V, A plus g, b) and 1 storer
        #                             warp (async stores of O and optional H).
        with T.Kernel(T.ceildiv(DV, block_DV) * batch_size * H, threads=384) as (bbhv,):
            bbh, bv = bbhv // T.ceildiv(DV, block_DV), bbhv % T.ceildiv(DV, block_DV)
            bb, bh = bbh // H, bbh % H
            bhg = bh // (H // Hg)

            DV0_start = bv * block_DV
            DV0_end = DV0_start + half_DV
            DV1_start = DV0_end
            DV1_end = DV0_start + block_DV

            batch_idx = T.alloc_var("int32")
            seq_start_idx = T.alloc_var("int32")
            seq_end_idx = T.alloc_var("int32")
            chunk_start_idx = T.alloc_var("int32")

            batch_idx = 0 if is_varlen else bb
            seq_start_idx = cu_seqlens[bb] if is_varlen else 0
            seq_end_idx = cu_seqlens[bb + 1] if is_varlen else num_tokens
            chunk_start_idx = chunk_offsets[bb] if is_varlen else 0

            raw_batch_idx = T.alloc_var("int32")
            raw_seq_end_idx = T.alloc_var("int32")
            need_store_final_state = T.alloc_var("bool")
            raw_batch_idx = cp_seq_map[bb] if is_cp else bb
            raw_seq_end_idx = (
                raw_cu_seqlens[raw_batch_idx + 1] if is_cp else seq_end_idx
            )
            need_store_final_state = store_final_state & (
                raw_seq_end_idx == seq_end_idx
            )

            num_iters = T.alloc_var("int32")
            num_iters = T.ceildiv(seq_end_idx - seq_start_idx, block_S)

            # Shared memory footprint at block_DV=128 is ~98 KB (< 99 KB SM120 limit).
            # v_shared_{0,1} are reused in-place (V -> W -> Vd), and vn_shared_{0,1}
            # are reused per chunk (V' -> O) to eliminate separate vd_shared/o_shared.
            q_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            k_shared = T.alloc_shared((2, block_S, DK), dtype=qkva_dtype)
            v_shared_0 = T.alloc_shared((2, block_S, half_DV), dtype=qkva_dtype)
            v_shared_1 = T.alloc_shared((2, block_S, half_DV), dtype=qkva_dtype)
            a_shared = T.alloc_shared((2, block_S, block_S), dtype=qkva_dtype)
            g_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            b_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")

            h_shared_0 = T.alloc_shared(
                (half_DV, DK) if state_v_first else (DK, half_DV),
                dtype=qkva_dtype,
            )
            h_shared_1 = T.alloc_shared(
                (half_DV, DK) if state_v_first else (DK, half_DV),
                dtype=qkva_dtype,
            )
            vn_shared_0 = T.alloc_shared((block_S, half_DV), dtype=qkva_dtype)
            vn_shared_1 = T.alloc_shared((block_S, half_DV), dtype=qkva_dtype)
            p_shared = T.alloc_shared((2, block_S, block_S), dtype=qkva_dtype)
            g_exp_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            g_inv_exp_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")
            g_rev_exp_shared = T.alloc_shared((2, block_S), dtype=accum_dtype, scope="shared")

            # Per-WG register fragments (128 threads per math WG).
            h_frag_0 = T.alloc_fragment(
                (half_DV, DK) if state_v_first else (DK, half_DV),
                dtype=accum_dtype,
            )
            v_frag_0 = T.alloc_fragment((block_S, half_DV), dtype=accum_dtype)
            g_frag_0 = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_last_0 = T.alloc_local((1,), dtype=accum_dtype)

            h_frag_1 = T.alloc_fragment(
                (half_DV, DK) if state_v_first else (DK, half_DV),
                dtype=accum_dtype,
            )
            v_frag_1 = T.alloc_fragment((block_S, half_DV), dtype=accum_dtype)
            o_frag_1 = T.alloc_fragment((block_S, half_DV), dtype=accum_dtype)
            p_frag_1 = T.alloc_fragment((block_S, block_S), dtype=accum_dtype)
            g_last_1 = T.alloc_local((1,), dtype=accum_dtype)

            data_is_ready = T.alloc_barrier(arrive_count=[96] * 2)
            data_is_free = T.alloc_barrier(arrive_count=[256] * 2)
            bar_ag_ready = T.alloc_barrier(arrive_count=[128] * 2)
            bar_pg_ready = T.alloc_barrier(arrive_count=[128] * 2)

            bar_h0_ready = T.alloc_barrier(arrive_count=128)
            bar_h0_free = T.alloc_barrier(arrive_count=32)
            bar_h1_ready = T.alloc_barrier(arrive_count=128)
            bar_h1_free = T.alloc_barrier(arrive_count=32)

            bar_o0_ready = T.alloc_barrier(arrive_count=128)
            bar_o0_free = T.alloc_barrier(arrive_count=32)
            bar_o1_ready = T.alloc_barrier(arrive_count=128)
            bar_o1_free = T.alloc_barrier(arrive_count=32)

            T.use_swizzle(10)

            tx = T.get_thread_binding()

            PRODUCER_NREG = 32
            MATH_NREG = 112 if block_DV == 32 else 232

            if tx < 128:
                T.set_max_nreg(MATH_NREG, 1)

                # Initialize recurrent state slice S0
                if use_initial_state:
                    if state_v_first:
                        T.copy(h0[bb, bh, DV0_start:DV0_end, 0:DK], h_frag_0)
                    else:
                        T.copy(h0[bb, bh, 0:DK, DV0_start:DV0_end], h_frag_0)
                else:
                    T.clear(h_frag_0)

                for i_s in T.serial(num_iters):
                    stage = i_s % 2
                    phase = (i_s // 2) % 2
                    left = seq_start_idx + i_s * block_S

                    T.barrier_wait(data_is_ready[stage], phase)
                    # Prevent nvcc/cicc from hoisting read-only g_shared/b_shared loads
                    # across mbarrier_wait (which lacks a memory clobber).
                    T.call_extern("void", "__threadfence_block")

                    # Precompute 1D exp2 factors and Ag = lower(G) * A * b
                    g_last_val = g_shared[stage, block_S - 1]
                    for j_s in T.Parallel(block_S):
                        g_val = g_shared[stage, j_s]
                        g_exp_shared[stage, j_s] = T.exp2(g_val * LOG2E)
                        g_inv_exp_shared[stage, j_s] = T.exp2(-g_val * LOG2E)
                        g_rev_exp_shared[stage, j_s] = T.if_then_else(
                            left + j_s < seq_end_idx,
                            T.exp2((g_last_val - g_val) * LOG2E),
                            0.0,
                        )

                    # Use 1D factored exp2(g_i - g_j) = exp2(g_i) * exp2(-g_j) when
                    # g_last >= -80 (no FP32 overflow), with exact 2D fallback otherwise.
                    if g_last_val >= -80.0:
                        for j_s, j_t in T.Parallel(block_S, block_S):
                            g_frag_0[j_s, j_t] = T.if_then_else(
                                j_s >= j_t,
                                g_exp_shared[stage, j_s]
                                * g_inv_exp_shared[stage, j_t]
                                * a_shared[stage, j_s, j_t]
                                * b_shared[stage, j_t],
                                0.0,
                            )
                    else:
                        for j_s, j_t in T.Parallel(block_S, block_S):
                            g_frag_0[j_s, j_t] = T.if_then_else(
                                j_s >= j_t,
                                T.exp2(
                                    (g_shared[stage, j_s] - g_shared[stage, j_t])
                                    * LOG2E
                                )
                                * a_shared[stage, j_s, j_t]
                                * b_shared[stage, j_t],
                                0.0,
                            )
                    T.copy(g_frag_0, a_shared[stage, :, :])
                    T.barrier_arrive(bar_ag_ready[stage])

                    # Stage S0 -> h_shared_0
                    if store_h:
                        T.barrier_wait(bar_h0_free, (i_s + 1) % 2)
                    T.copy(h_frag_0, h_shared_0)
                    if store_h:
                        T.fence_proxy_async()
                        T.barrier_arrive(bar_h0_ready)

                    # U0 = K @ S0
                    if state_v_first:
                        T.gemm(
                            k_shared[stage, :, :],
                            h_shared_0,
                            v_frag_0,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    else:
                        T.gemm(
                            k_shared[stage, :, :],
                            h_shared_0,
                            v_frag_0,
                            clear_accum=True,
                        )

                    # W0 = V0 - g * U0 -> in-place v_shared_0[stage]
                    for j_s, j_v in T.Parallel(block_S, half_DV):
                        v_frag_0[j_s, j_v] = (
                            v_shared_0[stage, j_s, j_v]
                            - g_exp_shared[stage, j_s] * v_frag_0[j_s, j_v]
                        )
                    T.copy(v_frag_0, v_shared_0[stage, :, :])

                    # Vd0 = Ag @ W0 -> in-place v_shared_0[stage]
                    T.gemm(
                        a_shared[stage, :, :],
                        v_shared_0[stage, :, :],
                        v_frag_0,
                        clear_accum=True,
                    )
                    if store_o:
                        T.copy(v_frag_0, v_shared_0[stage, :, :])

                    # V'0 = (g_last / g) * Vd0 -> vn_shared_0
                    if store_o:
                        T.barrier_wait(bar_o0_free, (i_s + 1) % 2)
                    for j_s, j_v in T.Parallel(block_S, half_DV):
                        v_frag_0[j_s, j_v] *= g_rev_exp_shared[stage, j_s]
                    T.copy(v_frag_0, vn_shared_0)

                    # S0 = g_last * S0 + K^T @ V'0
                    g_last_0[0] = g_exp_shared[stage, block_S - 1]
                    if state_v_first:
                        for j_v, j_k in T.Parallel(half_DV, DK):
                            h_frag_0[j_v, j_k] *= g_last_0[0]
                        T.gemm(
                            vn_shared_0,
                            k_shared[stage, :, :],
                            h_frag_0,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        for j_k, j_v in T.Parallel(DK, half_DV):
                            h_frag_0[j_k, j_v] *= g_last_0[0]
                        T.gemm(
                            k_shared[stage, :, :],
                            vn_shared_0,
                            h_frag_0,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    # O0 = scale * g * (Q @ S0) + Pg @ Vd0 -> vn_shared_0 -> storer warp
                    if store_o:
                        if state_v_first:
                            T.gemm(
                                q_shared[stage, :, :],
                                h_shared_0,
                                v_frag_0,
                                transpose_B=True,
                                clear_accum=True,
                            )
                        else:
                            T.gemm(
                                q_shared[stage, :, :],
                                h_shared_0,
                                v_frag_0,
                                clear_accum=True,
                            )
                        for j_s, j_v in T.Parallel(block_S, half_DV):
                            v_frag_0[j_s, j_v] *= scale * g_exp_shared[stage, j_s]
                        T.barrier_wait(bar_pg_ready[stage], phase)
                        T.gemm(
                            p_shared[stage, :, :],
                            v_shared_0[stage, :, :],
                            v_frag_0,
                            clear_accum=False,
                        )
                        T.copy(v_frag_0, vn_shared_0)
                        T.fence_proxy_async()
                        T.barrier_arrive(bar_o0_ready)

                    T.barrier_arrive(data_is_free[stage])

                # Store final state slice S0
                if need_store_final_state:
                    if state_v_first:
                        T.copy(
                            h_frag_0,
                            ht[raw_batch_idx, bh, DV0_start:DV0_end, 0:DK],
                        )
                    else:
                        T.copy(
                            h_frag_0,
                            ht[raw_batch_idx, bh, 0:DK, DV0_start:DV0_end],
                        )

            elif tx < 256:
                T.set_max_nreg(MATH_NREG, 1)

                # Initialize recurrent state slice S1
                if use_initial_state:
                    if state_v_first:
                        T.copy(h0[bb, bh, DV1_start:DV1_end, 0:DK], h_frag_1)
                    else:
                        T.copy(h0[bb, bh, 0:DK, DV1_start:DV1_end], h_frag_1)
                else:
                    T.clear(h_frag_1)

                for i_s in T.serial(num_iters):
                    stage = i_s % 2
                    phase = (i_s // 2) % 2

                    T.barrier_wait(data_is_ready[stage], phase)
                    T.call_extern("void", "__threadfence_block")

                    # Stage S1 -> h_shared_1 in parallel with WG0 exp2/Ag
                    if store_h:
                        T.barrier_wait(bar_h1_free, (i_s + 1) % 2)
                    T.copy(h_frag_1, h_shared_1)
                    if store_h:
                        T.fence_proxy_async()
                        T.barrier_arrive(bar_h1_ready)

                    # Tensor Core burst: P = Q @ K^T, U1 = K @ S1, O1 = Q @ S1
                    if store_o:
                        T.gemm(
                            q_shared[stage, :, :],
                            k_shared[stage, :, :],
                            p_frag_1,
                            transpose_B=True,
                            clear_accum=True,
                        )
                    if state_v_first:
                        T.gemm(
                            k_shared[stage, :, :],
                            h_shared_1,
                            v_frag_1,
                            transpose_B=True,
                            clear_accum=True,
                        )
                        if store_o:
                            T.gemm(
                                q_shared[stage, :, :],
                                h_shared_1,
                                o_frag_1,
                                transpose_B=True,
                                clear_accum=True,
                            )
                    else:
                        T.gemm(
                            k_shared[stage, :, :],
                            h_shared_1,
                            v_frag_1,
                            clear_accum=True,
                        )
                        if store_o:
                            T.gemm(
                                q_shared[stage, :, :],
                                h_shared_1,
                                o_frag_1,
                                clear_accum=True,
                            )

                    # Wait for WG0's decay vectors and Ag
                    T.barrier_wait(bar_ag_ready[stage], phase)
                    T.call_extern("void", "__threadfence_block")

                    # Pg = scale * lower(G) * P -> p_shared[stage]
                    if store_o:
                        g_last_val = g_shared[stage, block_S - 1]
                        if g_last_val >= -80.0:
                            for j_s, j_t in T.Parallel(block_S, block_S):
                                p_frag_1[j_s, j_t] = T.if_then_else(
                                    j_s >= j_t,
                                    p_frag_1[j_s, j_t]
                                    * scale
                                    * g_exp_shared[stage, j_s]
                                    * g_inv_exp_shared[stage, j_t],
                                    0.0,
                                )
                        else:
                            for j_s, j_t in T.Parallel(block_S, block_S):
                                p_frag_1[j_s, j_t] = T.if_then_else(
                                    j_s >= j_t,
                                    p_frag_1[j_s, j_t]
                                    * scale
                                    * T.exp2(
                                        (g_shared[stage, j_s] - g_shared[stage, j_t])
                                        * LOG2E
                                    ),
                                    0.0,
                                )
                        T.copy(p_frag_1, p_shared[stage, :, :])
                        T.barrier_arrive(bar_pg_ready[stage])

                    # W1 = V1 - g * U1 -> in-place v_shared_1[stage]
                    for j_s, j_v in T.Parallel(block_S, half_DV):
                        v_frag_1[j_s, j_v] = (
                            v_shared_1[stage, j_s, j_v]
                            - g_exp_shared[stage, j_s] * v_frag_1[j_s, j_v]
                        )
                    T.copy(v_frag_1, v_shared_1[stage, :, :])

                    # Vd1 = Ag @ W1 -> in-place v_shared_1[stage]
                    T.gemm(
                        a_shared[stage, :, :],
                        v_shared_1[stage, :, :],
                        v_frag_1,
                        clear_accum=True,
                    )
                    if store_o:
                        T.copy(v_frag_1, v_shared_1[stage, :, :])

                    # V'1 = (g_last / g) * Vd1 -> vn_shared_1
                    if store_o:
                        T.barrier_wait(bar_o1_free, (i_s + 1) % 2)
                    for j_s, j_v in T.Parallel(block_S, half_DV):
                        v_frag_1[j_s, j_v] *= g_rev_exp_shared[stage, j_s]
                    T.copy(v_frag_1, vn_shared_1)

                    # S1 = g_last * S1 + K^T @ V'1
                    g_last_1[0] = g_exp_shared[stage, block_S - 1]
                    if state_v_first:
                        for j_v, j_k in T.Parallel(half_DV, DK):
                            h_frag_1[j_v, j_k] *= g_last_1[0]
                        T.gemm(
                            vn_shared_1,
                            k_shared[stage, :, :],
                            h_frag_1,
                            transpose_A=True,
                            clear_accum=False,
                        )
                    else:
                        for j_k, j_v in T.Parallel(DK, half_DV):
                            h_frag_1[j_k, j_v] *= g_last_1[0]
                        T.gemm(
                            k_shared[stage, :, :],
                            vn_shared_1,
                            h_frag_1,
                            transpose_A=True,
                            clear_accum=False,
                        )

                    # O1 = scale * g * O1 + Pg @ Vd1 -> vn_shared_1 -> storer warp
                    if store_o:
                        for j_s, j_v in T.Parallel(block_S, half_DV):
                            o_frag_1[j_s, j_v] *= scale * g_exp_shared[stage, j_s]
                        T.gemm(
                            p_shared[stage, :, :],
                            v_shared_1[stage, :, :],
                            o_frag_1,
                            clear_accum=False,
                        )
                        T.copy(o_frag_1, vn_shared_1)
                        T.fence_proxy_async()
                        T.barrier_arrive(bar_o1_ready)

                    T.barrier_arrive(data_is_free[stage])

                # Store final state slice S1
                if need_store_final_state:
                    if state_v_first:
                        T.copy(
                            h_frag_1,
                            ht[raw_batch_idx, bh, DV1_start:DV1_end, 0:DK],
                        )
                    else:
                        T.copy(
                            h_frag_1,
                            ht[raw_batch_idx, bh, 0:DK, DV1_start:DV1_end],
                        )

            else:
                T.set_max_nreg(PRODUCER_NREG, 0)

                if tx < 256 + 32:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load Q and K
                        if right <= seq_end_idx:
                            T.tma_copy(
                                q[batch_idx, left:right, bhg, 0:DK],
                                q_shared[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                            T.tma_copy(
                                k[batch_idx, left:right, bhg, 0:DK],
                                k_shared[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                        else:
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    q_shared[i_s % 2, j_s, j_k] = q[
                                        batch_idx, left + j_s, bhg, j_k
                                    ]
                                else:
                                    q_shared[i_s % 2, j_s, j_k] = 0
                            for j_s, j_k in T.Parallel(block_S, DK):
                                if left + j_s < seq_end_idx:
                                    k_shared[i_s % 2, j_s, j_k] = k[
                                        batch_idx, left + j_s, bhg, j_k
                                    ]
                                else:
                                    k_shared[i_s % 2, j_s, j_k] = 0

                        T.barrier_arrive(data_is_ready[i_s % 2])

                elif tx < 256 + 64:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load V (split across WG0/WG1 halves) and beta
                        if right <= seq_end_idx:
                            T.tma_copy(
                                v[batch_idx, left:right, bh, DV0_start:DV0_end],
                                v_shared_0[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                            T.tma_copy(
                                v[batch_idx, left:right, bh, DV1_start:DV1_end],
                                v_shared_1[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                            for j_s in T.Parallel(block_S):
                                b_shared[i_s % 2, j_s] = b[batch_idx, left + j_s, bh]
                        else:
                            for j_s, j_v in T.Parallel(block_S, half_DV):
                                if left + j_s < seq_end_idx:
                                    v_shared_0[i_s % 2, j_s, j_v] = v[
                                        batch_idx, left + j_s, bh, DV0_start + j_v
                                    ]
                                    v_shared_1[i_s % 2, j_s, j_v] = v[
                                        batch_idx, left + j_s, bh, DV1_start + j_v
                                    ]
                                else:
                                    v_shared_0[i_s % 2, j_s, j_v] = 0
                                    v_shared_1[i_s % 2, j_s, j_v] = 0
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    b_shared[i_s % 2, j_s] = b[batch_idx, left + j_s, bh]
                                else:
                                    b_shared[i_s % 2, j_s] = 0

                        T.barrier_arrive(data_is_ready[i_s % 2])

                elif tx < 256 + 96:
                    for i_s in T.serial(num_iters):
                        T.barrier_wait(data_is_free[i_s % 2], (i_s // 2 + 1) % 2)
                        left = seq_start_idx + i_s * block_S
                        right = left + block_S

                        # Load A and gamma
                        if right <= seq_end_idx:
                            T.tma_copy(
                                a[batch_idx, left:right, bh, 0:block_S],
                                a_shared[i_s % 2, :, :],
                                barrier=data_is_ready[i_s % 2],
                            )
                            for j_s in T.Parallel(block_S):
                                g_shared[i_s % 2, j_s] = g[batch_idx, left + j_s, bh]
                        else:
                            for j_s, j_t in T.Parallel(block_S, block_S):
                                if left + j_s < seq_end_idx:
                                    a_shared[i_s % 2, j_s, j_t] = a[
                                        batch_idx, left + j_s, bh, j_t
                                    ]
                                else:
                                    a_shared[i_s % 2, j_s, j_t] = 0
                            for j_s in T.Parallel(block_S):
                                if left + j_s < seq_end_idx:
                                    g_shared[i_s % 2, j_s] = g[batch_idx, left + j_s, bh]
                                else:
                                    g_shared[i_s % 2, j_s] = g[
                                        batch_idx, seq_end_idx - 1, bh
                                    ]

                        T.barrier_arrive(data_is_ready[i_s % 2])

                else:
                    if store_h or store_o:
                        for i_s in T.serial(num_iters):
                            left = seq_start_idx + i_s * block_S
                            right = left + block_S

                            # Store chunk states S1, S0 asynchronously
                            if store_h:
                                T.barrier_wait(bar_h1_ready, i_s % 2)
                                if state_v_first:
                                    T.copy(
                                        h_shared_1,
                                        h[
                                            batch_idx,
                                            chunk_start_idx + i_s,
                                            bh,
                                            DV1_start:DV1_end,
                                            0:DK,
                                        ],
                                    )
                                else:
                                    T.copy(
                                        h_shared_1,
                                        h[
                                            batch_idx,
                                            chunk_start_idx + i_s,
                                            bh,
                                            0:DK,
                                            DV1_start:DV1_end,
                                        ],
                                    )
                                T.barrier_arrive(bar_h1_free)

                                T.barrier_wait(bar_h0_ready, i_s % 2)
                                if state_v_first:
                                    T.copy(
                                        h_shared_0,
                                        h[
                                            batch_idx,
                                            chunk_start_idx + i_s,
                                            bh,
                                            DV0_start:DV0_end,
                                            0:DK,
                                        ],
                                    )
                                else:
                                    T.copy(
                                        h_shared_0,
                                        h[
                                            batch_idx,
                                            chunk_start_idx + i_s,
                                            bh,
                                            0:DK,
                                            DV0_start:DV0_end,
                                        ],
                                    )
                                T.barrier_arrive(bar_h0_free)

                            # Store output slices O0, O1 asynchronously
                            if store_o:
                                T.barrier_wait(bar_o0_ready, i_s % 2)
                                if right <= seq_end_idx:
                                    T.copy(
                                        vn_shared_0,
                                        o[batch_idx, left:right, bh, DV0_start:DV0_end],
                                    )
                                else:
                                    for j_s, j_v in T.Parallel(block_S, half_DV):
                                        if left + j_s < seq_end_idx:
                                            o[
                                                batch_idx,
                                                left + j_s,
                                                bh,
                                                DV0_start + j_v,
                                            ] = vn_shared_0[j_s, j_v]
                                T.barrier_arrive(bar_o0_free)

                                T.barrier_wait(bar_o1_ready, i_s % 2)
                                if right <= seq_end_idx:
                                    T.copy(
                                        vn_shared_1,
                                        o[batch_idx, left:right, bh, DV1_start:DV1_end],
                                    )
                                else:
                                    for j_s, j_v in T.Parallel(block_S, half_DV):
                                        if left + j_s < seq_end_idx:
                                            o[
                                                batch_idx,
                                                left + j_s,
                                                bh,
                                                DV1_start + j_v,
                                            ] = vn_shared_1[j_s, j_v]
                                T.barrier_arrive(bar_o1_free)

                        # Zero only the trailing padding of the final sequence buffer.
                        if store_o and bb == batch_size - 1:
                            for i_pad in T.serial(num_tokens - seq_end_idx):
                                for j_v in T.Parallel(block_DV):
                                    o[
                                        batch_idx,
                                        seq_end_idx + i_pad,
                                        bh,
                                        DV0_start + j_v,
                                    ] = 0

    return tilelang_fused_chunk_gdr_fwd_kernel


def fused_gdr_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    g: torch.Tensor,
    b: torch.Tensor,
    scale: float | None = None,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    output_h: bool = False,
    output_o: bool = True,
    cu_seqlens: torch.LongTensor | None = None,
    cp_seq_map: torch.LongTensor | None = None,
    raw_cu_seqlens: torch.LongTensor | None = None,
    state_v_first: bool = False,
):
    batch_size, num_tokens, Hg, K = k.shape
    _, _, H, V = v.shape
    chunk_size = a.shape[-1]
    scale = scale or K ** (-0.5)
    assert K == V == 128
    assert chunk_size == 32
    output_final_state = output_final_state or False
    output_h = output_h or False
    output_o = output_o if output_o is not None else True

    if cu_seqlens is None:
        real_batch_size = batch_size
        num_chunks = tilelang.cdiv(num_tokens, chunk_size) if output_h else 0
        cu_seqlens = torch.empty((batch_size + 1), dtype=torch.int32, device=k.device)
        chunk_offsets = torch.empty(
            (batch_size + 1), dtype=torch.int32, device=k.device
        )
        seqlen_dtype = torch.int32
        is_varlen = False
    else:
        real_batch_size = len(cu_seqlens) - 1
        chunk_offsets, num_chunks = prepare_chunk_offsets(cu_seqlens, chunk_size)
        chunk_offsets = chunk_offsets.to(cu_seqlens.dtype)
        num_chunks = num_chunks if output_h else 0
        seqlen_dtype = cu_seqlens.dtype
        is_varlen = True

    if cp_seq_map is None:
        cp_seq_map = torch.empty(
            (real_batch_size,), dtype=seqlen_dtype, device=k.device
        )
        is_cp = False
    else:
        is_cp = True

    use_initial_state = initial_state is not None
    if initial_state is None:
        initial_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    h = torch.empty(
        (batch_size, num_chunks, H, V, K)
        if state_v_first
        else (batch_size, num_chunks, H, K, V),
        dtype=k.dtype,
        device=k.device,
    )
    if raw_cu_seqlens is None:
        raw_cu_seqlens = torch.empty(
            (real_batch_size + 1,), dtype=seqlen_dtype, device=k.device
        )
        final_state = torch.empty(
            (real_batch_size, H, V, K)
            if state_v_first
            else (real_batch_size, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    else:
        final_state = torch.empty(
            (raw_cu_seqlens.shape[0] - 1, H, V, K)
            if state_v_first
            else (raw_cu_seqlens.shape[0] - 1, H, K, V),
            dtype=torch.float32,
            device=k.device,
        )
    # Valid tokens are fully overwritten by the fused kernel. In varlen mode
    # the final sequence CTA also clears only the actual backing-buffer tail,
    # avoiding a redundant full-output memset on every forward pass.
    o = torch.empty_like(v)

    block_DV = _select_block_dv(real_batch_size * H, V)

    tilelang_fused_chunk_gdr_fwd_kernel = tilelang_fused_chunk_gdr_fwd(
        H,
        Hg,
        K,
        V,
        chunk_size,
        scale,
        qkva_dtype=q.dtype,
        g_dtype=g.dtype,
        b_dtype=b.dtype,
        h0_dtype=initial_state.dtype,
        ht_dtype=final_state.dtype,
        h_dtype=h.dtype,
        o_dtype=o.dtype,
        seqlen_dtype=seqlen_dtype,
        accum_dtype="float32",
        use_initial_state=use_initial_state,
        store_final_state=output_final_state,
        store_h=output_h,
        store_o=output_o,
        is_varlen=is_varlen,
        is_cp=is_cp,
        state_v_first=state_v_first,
        block_DV=block_DV,
    )
    tilelang_fused_chunk_gdr_fwd_kernel(
        q,
        k,
        v,
        a,
        g,
        b,
        initial_state,
        cu_seqlens,
        chunk_offsets,
        cp_seq_map,
        raw_cu_seqlens,
        o,
        h,
        final_state,
    )

    if not output_final_state:
        final_state = None
    if not output_h:
        h = None
    if not output_o:
        o = None

    return o, h, final_state
