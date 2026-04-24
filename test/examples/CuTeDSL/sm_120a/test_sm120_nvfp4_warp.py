# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

import pytest
import torch

import cutlass
import cutlass.cute as cute
from cutlass.cute.nvgpu import warp
from cutlass.cute.runtime import from_dlpack


pytestmark = [pytest.mark.arch(["120a"])]


@cute.kernel
def _sm120_mxf4nvf4_mma_unpack_kernel(out: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()

    mma_op = warp.MmaMXF4NVF4Op(
        cutlass.Float4E2M1FN, cutlass.Float32, cutlass.Float8E4M3FN
    )
    tiled_mma = cute.make_tiled_mma(mma_op)

    a = cute.make_rmem_tensor(
        tiled_mma.partition_shape_A((16, 64)), cutlass.Float4E2M1FN
    )
    b = cute.make_rmem_tensor(
        tiled_mma.partition_shape_B((8, 64)), cutlass.Float4E2M1FN
    )
    acc = cute.make_rmem_tensor(
        tiled_mma.partition_shape_C((16, 8)), cutlass.Float32
    )
    sfa = warp.make_mxf4nvf4_sfa_fragment()
    sfb = warp.make_mxf4nvf4_sfb_fragment()

    cute.recast_tensor(a, cutlass.Int32).fill(0x22222222)
    cute.recast_tensor(b, cutlass.Int32).fill(0x22222222)
    acc.fill(0.0)
    sfa.fill(1.0)
    sfb.fill(1.0)

    warp.mma_unpack(tiled_mma, acc, (a, sfa), (b, sfb), acc)

    acc_size = cute.size(acc)
    for i in cutlass.range(acc_size, unroll_full=True):
        out[tidx * acc_size + i] = acc[i]


@cute.kernel
def _sm120_mxf4nvf4_gemm_sequence_kernel(out: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()

    mma_op = warp.MmaMXF4NVF4Op(
        cutlass.Float4E2M1FN, cutlass.Float32, cutlass.Float8E4M3FN
    )
    tiled_mma = cute.make_tiled_mma(mma_op)

    a = cute.make_rmem_tensor(
        tiled_mma.partition_shape_A((16, 64)), cutlass.Float4E2M1FN
    )
    b = cute.make_rmem_tensor(
        tiled_mma.partition_shape_B((8, 64)), cutlass.Float4E2M1FN
    )
    acc = cute.make_rmem_tensor(
        tiled_mma.partition_shape_C((16, 8)), cutlass.Float32
    )
    sfa = warp.make_mxf4nvf4_sfa_fragment()
    sfb = warp.make_mxf4nvf4_sfb_fragment()

    cute.recast_tensor(a, cutlass.Int32).fill(0x22222222)
    cute.recast_tensor(b, cutlass.Int32).fill(0x22222222)
    acc.fill(0.0)
    sfa.fill(1.0)
    sfb.fill(1.0)

    cute.gemm(tiled_mma, acc, (a, sfa), (b, sfb), acc)

    acc_size = cute.size(acc)
    for i in cutlass.range(acc_size, unroll_full=True):
        out[tidx * acc_size + i] = acc[i]


@cute.kernel
def _sm120_mxf4nvf4_inline_ptx_kernel(out: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()

    ab_reg = warp.sm120_u8_broadcast_to_u32(cutlass.Int32(0x22))
    sf_reg = warp.sm120_u8_broadcast_to_u32(cutlass.Int32(0x38))

    d0, d1, d2, d3 = warp.sm120_mxf4nvf4_mma_ue4m3_inline_ptx(
        ab_reg,
        ab_reg,
        ab_reg,
        ab_reg,
        ab_reg,
        ab_reg,
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        sf_reg,
        sf_reg,
    )

    out[tidx * 4 + 0] = d0
    out[tidx * 4 + 1] = d1
    out[tidx * 4 + 2] = d2
    out[tidx * 4 + 3] = d3


@cute.jit
def _make_ldmatrix_smem_view(smem: cute.Tensor, mn: cutlass.Constexpr[int]):
    return cute.make_tensor(
        smem.iterator,
        cute.make_layout((mn, (8, 4)), stride=(64, (1, 16))),
    )


@cute.jit
def _fill_b4x16_p64_smem(smem: cute.Tensor, mn: cutlass.Constexpr[int]):
    tidx, _, _ = cute.arch.thread_idx()

    for i in cutlass.range_constexpr((mn * 64 + 31) // 32):
        flat = tidx + i * 32
        if flat < mn * 64:
            smem[flat // 64, flat % 64] = cutlass.Int8(0)

    for i in cutlass.range_constexpr((mn * 32 + 31) // 32):
        flat = tidx + i * 32
        if flat < mn * 32:
            row = flat // 32
            packed_k = flat - row * 32
            group = packed_k // 8
            in_group = packed_k - group * 8
            smem[row, group * 16 + in_group] = cutlass.Int8(0x22)


@cute.kernel
def _sm120_mxf4nvf4_ldmatrix_shift_bytes_kernel(out: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()

    mma_op = warp.MmaMXF4NVF4Op(
        cutlass.Float4E2M1FN, cutlass.Float32, cutlass.Float8E4M3FN
    )
    tiled_mma = cute.make_tiled_mma(mma_op)

    a_unpacked = cute.make_rmem_tensor(
        tiled_mma.partition_shape_A((16, 64)), cutlass.Int8
    )
    b_unpacked = cute.make_rmem_tensor(
        tiled_mma.partition_shape_B((8, 64)), cutlass.Int8
    )

    smem_a = cute.make_tensor(
        cute.arch.alloc_smem(cutlass.Int8, 16 * 64, alignment=16),
        cute.make_layout((16, 64), stride=(64, 1)),
    )
    smem_b = cute.make_tensor(
        cute.arch.alloc_smem(cutlass.Int8, 8 * 64, alignment=16),
        cute.make_layout((8, 64), stride=(64, 1)),
    )
    _fill_b4x16_p64_smem(smem_a, 16)
    _fill_b4x16_p64_smem(smem_b, 8)
    cute.arch.barrier()

    copy_atom = cute.make_copy_atom(
        warp.LdMatrix8x16x8bOp(num_matrices=1, unpack_bits=4),
        cutlass.Int8,
    )
    tiled_copy_a = cute.make_tiled_copy_A(copy_atom, tiled_mma)
    tiled_copy_b = cute.make_tiled_copy_B(copy_atom, tiled_mma)
    a_copy_view = tiled_copy_a.retile(a_unpacked)
    b_copy_view = tiled_copy_b.retile(b_unpacked)

    cute.copy(
        tiled_copy_a,
        tiled_copy_a.get_slice(tidx).partition_S(_make_ldmatrix_smem_view(smem_a, 16))[
            None, None, 0
        ],
        a_copy_view[None, None, 0],
    )
    warp.sm120_fp4_shift_A(tiled_mma, a_copy_view[None, None, 0])

    cute.copy(
        tiled_copy_b,
        tiled_copy_b.get_slice(tidx).partition_S(_make_ldmatrix_smem_view(smem_b, 8))[
            None, None, 0
        ],
        b_copy_view[None, None, 0],
    )
    warp.sm120_fp4_shift_B(tiled_mma, b_copy_view[None, None, 0])

    out[tidx] = cutlass.Float32(a_unpacked[0])
    out[tidx + 32] = cutlass.Float32(b_unpacked[0])


@cute.kernel
def _sm120_mxf4nvf4_ldmatrix_inline_ptx_kernel(out: cute.Tensor):
    tidx, _, _ = cute.arch.thread_idx()

    mma_op = warp.MmaMXF4NVF4Op(
        cutlass.Float4E2M1FN, cutlass.Float32, cutlass.Float8E4M3FN
    )
    tiled_mma = cute.make_tiled_mma(mma_op)

    smem_a = cute.make_tensor(
        cute.arch.alloc_smem(cutlass.Int8, 16 * 64, alignment=16),
        cute.make_layout((16, 64), stride=(64, 1)),
    )
    smem_b = cute.make_tensor(
        cute.arch.alloc_smem(cutlass.Int8, 8 * 64, alignment=16),
        cute.make_layout((8, 64), stride=(64, 1)),
    )
    _fill_b4x16_p64_smem(smem_a, 16)
    _fill_b4x16_p64_smem(smem_b, 8)
    cute.arch.barrier()

    copy_atom = cute.make_copy_atom(
        warp.LdMatrix8x16x8bOp(num_matrices=1, unpack_bits=4),
        cutlass.Int8,
    )
    tiled_copy_a = cute.make_tiled_copy_A(copy_atom, tiled_mma)
    tiled_copy_b = cute.make_tiled_copy_B(copy_atom, tiled_mma)
    smem_a_view = _make_ldmatrix_smem_view(smem_a, 16)
    smem_b_view = _make_ldmatrix_smem_view(smem_b, 8)
    a0, a1, a2, a3 = warp.sm120_mxf4nvf4_ldmatrix_A_regs(
        tiled_copy_a, tidx, smem_a_view
    )
    b0, b1 = warp.sm120_mxf4nvf4_ldmatrix_B_regs(
        tiled_copy_b, tidx, smem_b_view
    )
    sf_reg = warp.sm120_u8_broadcast_to_u32(cutlass.Int32(0x38))
    d0, d1, d2, d3 = warp.sm120_mxf4nvf4_mma_ue4m3_inline_ptx(
        a0,
        a1,
        a2,
        a3,
        b0,
        b1,
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        cutlass.Float32(0.0),
        sf_reg,
        sf_reg,
    )

    out[tidx * 4 + 0] = d0
    out[tidx * 4 + 1] = d1
    out[tidx * 4 + 2] = d2
    out[tidx * 4 + 3] = d3


@cute.jit
def _launch_mma_unpack(out: cute.Tensor):
    _sm120_mxf4nvf4_mma_unpack_kernel(out).launch(
        grid=[1, 1, 1], block=[32, 1, 1]
    )


@cute.jit
def _launch_gemm_sequence(out: cute.Tensor):
    _sm120_mxf4nvf4_gemm_sequence_kernel(out).launch(
        grid=[1, 1, 1], block=[32, 1, 1]
    )


@cute.jit
def _launch_inline_ptx(out: cute.Tensor):
    _sm120_mxf4nvf4_inline_ptx_kernel(out).launch(
        grid=[1, 1, 1], block=[32, 1, 1]
    )


@cute.jit
def _launch_ldmatrix_shift_bytes(out: cute.Tensor):
    _sm120_mxf4nvf4_ldmatrix_shift_bytes_kernel(out).launch(
        grid=[1, 1, 1], block=[32, 1, 1]
    )


@cute.jit
def _launch_ldmatrix_inline_ptx(out: cute.Tensor):
    _sm120_mxf4nvf4_ldmatrix_inline_ptx_kernel(out).launch(
        grid=[1, 1, 1], block=[32, 1, 1]
    )


def _run_kernel(host_fn):
    out = torch.zeros(128, device="cuda", dtype=torch.float32)
    out_cute = from_dlpack(out)

    cute.compile(host_fn, out_cute)(out_cute)
    torch.cuda.synchronize()
    return out


def test_sm120_mxf4nvf4_mma_unpack_accumulates_64():
    out = _run_kernel(_launch_mma_unpack)
    torch.testing.assert_close(out, torch.full_like(out, 64.0), rtol=0, atol=0)


def test_sm120_mxf4nvf4_gemm_sequence_accumulates_64():
    out = _run_kernel(_launch_gemm_sequence)
    torch.testing.assert_close(out, torch.full_like(out, 64.0), rtol=0, atol=0)


def test_sm120_mxf4nvf4_inline_ptx_accumulates_64():
    out = _run_kernel(_launch_inline_ptx)
    torch.testing.assert_close(out, torch.full_like(out, 64.0), rtol=0, atol=0)


def test_sm120_mxf4nvf4_ldmatrix_shift_moves_fp4_codes():
    out = _run_kernel(_launch_ldmatrix_shift_bytes)
    torch.testing.assert_close(
        out[:64], torch.full_like(out[:64], 8.0), rtol=0, atol=0
    )
    torch.testing.assert_close(out[64:], torch.zeros_like(out[64:]), rtol=0, atol=0)


def test_sm120_mxf4nvf4_ldmatrix_inline_ptx_accumulates_64():
    out = _run_kernel(_launch_ldmatrix_inline_ptx)
    torch.testing.assert_close(out, torch.full_like(out, 64.0), rtol=0, atol=0)


def test_sm120_fp4_ldmatrix_unpack_atom_is_exported():
    op = warp.LdMatrix8x16x8bOp(num_matrices=1, unpack_bits=4)

    assert op.unpack_bits == 4
