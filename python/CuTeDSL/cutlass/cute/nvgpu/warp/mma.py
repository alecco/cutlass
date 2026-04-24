# SPDX-FileCopyrightText: Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: LicenseRef-NvidiaProprietary
#
# Use of this software is governed by the terms and conditions of the
# NVIDIA End User License Agreement (EULA), available at:
# https://docs.nvidia.com/cutlass/latest/media/docs/pythonDSL/license.html
#
# Any use, reproduction, disclosure, or distribution of this software
# and related documentation outside the scope permitted by the EULA
# is strictly prohibited.

from dataclasses import dataclass
from typing import Type, Any, List, Tuple, Union

import enum
from cutlass import cute
from cutlass.base_dsl.arch import Arch
from cutlass.cutlass_dsl import T, dsl_user_op
from cutlass.cutlass_dsl import BaseDSL


from ..common import OpError
from ...typing import (
    Shape,
    Float4E2M1FN,
    Float8E8M0FNU,
    Float8E4M3FN,
    Float16,
    BFloat16,
    Float32,
    Boolean,
    Int8,
    Int32,
    Numeric,
    Pointer,
)
from ...core import _pack_shape
from ...typing import Tensor
from ...atom import MmaOp, Trait, make_atom

from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
import cutlass._mlir.dialects.cute as _cute_ir
import cutlass._mlir.dialects.cute_nvgpu as _cute_nvgpu_ir


####################################################################################################
#
# MMA Ops and Traits
#
####################################################################################################


class WarpMmaOp(MmaOp):
    """
    Base class for all warp-level MMA operations.
    """

    pass


@dataclass(frozen=True)
class MmaF16BF16Op(WarpMmaOp):
    """
    F16/BF16 warp-level MMA Operation.

    See the `PTX documentation <https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma>`__.
    This Operation covers the instructions using the ``.f16`` or ``.bf16`` qualifiers for the input operands.
    """

    ab_dtype: Type[Numeric]
    acc_dtype: Type[Numeric]
    shape_mnk: Shape

    def __post_init__(self) -> None:
        if self.ab_dtype not in [Float16, BFloat16]:
            raise OpError(
                self,
                "expects the 'ab_dtype' Op parameter to be one of Float16 or BFloat16",
            )
        if self.acc_dtype not in [Float16, Float32]:
            raise OpError(
                self,
                "expects the 'acc_dtype' Op parameter to be one of Float16 or Float32",
            )
        if (self.ab_dtype == BFloat16) and (self.acc_dtype != Float32):
            raise OpError(
                self,
                "expects the 'acc_dtype' Op parameter to be Float32 when 'ab_dtype' is BFloat16",
            )
        if self.shape_mnk not in [(16, 8, 8), (16, 8, 16)]:
            raise OpError(
                self,
                "expects the 'shape_mnk' Op parameter to be one of (16,8,8) or (16,8,16)",
            )

    def _make_trait(self, *, loc=None, ip=None, **kwargs) -> "MmaF16BF16Trait":
        shape_mnk = _pack_shape(self.shape_mnk, loc=loc, ip=ip)
        ty = _cute_nvgpu_ir.MmaAtomSM80Type.get(
            shape_mnk.type.attribute,
            self.ab_dtype.mlir_type,
            self.ab_dtype.mlir_type,
            self.acc_dtype.mlir_type,
        )
        return MmaF16BF16Trait(make_atom(ty, loc=loc, ip=ip))

    def __str__(self) -> str:
        return (
            "warp-level F16/BF16 MMA Operation"
            + f"\n  A/B data type         = {self.ab_dtype}"
            + f"\n  Accumulator data type = {self.acc_dtype}"
            + f"\n  Instruction shape MNK = {self.shape_mnk}"
        )

    def _verify_fragment_A(self, input: Tensor, *, loc=None, ip=None):
        pass

    def _verify_fragment_B(self, input: Tensor, *, loc=None, ip=None):
        pass


class MmaF16BF16Trait(Trait):
    pass


# Base class for SM120 Blockscaled MMA Ops
@dataclass(frozen=True)
class MmaSM120BlockScaledOp(MmaOp):
    ab_dtype: Type[Numeric]
    acc_dtype: Type[Numeric]
    shape_mnk: Shape
    sf_type: Type[Numeric]
    sf_vec_size: int
    use_sf_layout_TV: bool = False

    admissible_archs = [
        "sm_120a",
    ]

    def __post_init__(self) -> None:
        # Verify arch
        arch = BaseDSL._get_dsl().get_arch_enum()
        if not arch == Arch.sm_120a:
            raise OpError(
                self,
                f"expects arch to be one of {self.admissible_archs}, but got {arch}",
                suggestion="Ensure env CUTE_DSL_ARCH matches your GPU architecture",
            )
        if self.ab_dtype != Float4E2M1FN:
            raise OpError(
                self,
                "expects the 'ab_dtype' Op parameter to be Float4E2M1FN",
            )
        if self.acc_dtype != Float32:
            raise OpError(
                self,
                "expects the 'acc_dtype' Op parameter to be Float32",
            )
        if self.shape_mnk != (16, 8, 64):
            raise OpError(
                self,
                "expects the 'shape_mnk' Op parameter to be (16,8,64)",
            )

        if self.sf_vec_size == 16:
            if self.sf_type != Float8E4M3FN:
                raise OpError(
                    self,
                    "expects the 'sf_type' Op parameter to be Float8E4M3FN",
                )
        elif self.sf_vec_size == 32:
            if self.sf_type != Float8E8M0FNU:
                raise OpError(
                    self,
                    "expects the 'sf_type' Op parameter to be Float8E8M0FNU",
                )
        else:
            raise OpError(
                self,
                "expects the 'sf_vec_size' Op parameter to be 16 or 32",
            )

    def __str__(self) -> str:
        return (
            "warp-level MXF4/MXF4NVF4 MMA Operation"
            + f"\n  A/B data type         = {self.ab_dtype}"
            + f"\n  Accumulator data type = {self.acc_dtype}"
            + f"\n  Instruction shape MNK = {self.shape_mnk}"
            + f"\n  Vector size           = {self.sf_vec_size}"
            + f"\n  SF data type          = {self.sf_type}"
        )

    def _verify_fragment_A(self, input: Tensor, *, loc=None, ip=None):
        pass

    def _verify_fragment_B(self, input: Tensor, *, loc=None, ip=None):
        pass


class Field(enum.Enum):
    """
    An enumeration for the fields of the MMA Atom that can be modified at runtime.
    """

    ACCUMULATE = "accum_c"
    SFA = "sf_a"
    SFB = "sf_b"

    def __str__(self) -> str:
        return f"{self.__class__.__name__}.{self.name}"

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}.{self.name}>"

    def _to_ir_field_name(self) -> str:
        return self.value


class MmaBlockScaledTrait(Trait):
    admissible_fields = [
        Field.ACCUMULATE,
        Field.SFA,
        Field.SFB,
    ]

    def set(self, field, value, *, loc=None, ip=None) -> None:
        if field not in self.admissible_fields:
            raise ValueError(
                f"expects field to be one of {self.admissible_fields}, but got {field}"
            )
        if field == Field.ACCUMULATE:
            value = Boolean(value).ir_value(loc=loc, ip=ip)
        elif field in [Field.SFA, Field.SFB]:
            if not isinstance(value, Pointer):
                raise ValueError(
                    f"expects value to be a pointer for {field}, but got {type(value).__name__}"
                )
            value = value.value

        field_name = f"#cute_nvgpu.atom_mma_field_sm120_block_scaled<{field._to_ir_field_name()}>"
        attr = ir.Attribute.parse(field_name)
        self.value = _cute_nvgpu_ir.atom_set_value(
            self.value, attr, value, loc=loc, ip=ip
        )

    def get(self, field, *, loc=None, ip=None) -> Any:
        if field not in [Field.ACCUMULATE]:
            raise ValueError(f"the get method for {field} is not supported")
        field_name = f"#cute_nvgpu.atom_mma_field_sm120_block_scaled<{field._to_ir_field_name()}>"
        attr = ir.Attribute.parse(field_name)
        return _cute_nvgpu_ir.atom_get_value(
            Boolean.mlir_type, self.value, attr, loc=loc, ip=ip
        )


#
# MXF4 MMA
#


@dataclass(frozen=True)
class MmaMXF4Op(MmaSM120BlockScaledOp):
    """
    MXF4 warp-level MMA Operation.

    See the `PTX documentation <https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma>`__.
    This Operation covers the instructions using the ``.e2m1`` qualifiers for the input operands.
    .kind           = {.kind::mxf4};
    .scale_vec_size = {.scale_vec::2X};
    .stype          = {.ue8m0};
    """

    descriptive_name = "warp-level MXF4 MMA Operation"

    def __init__(
        self,
        ab_dtype: Type[Numeric],
        acc_dtype: Type[Numeric],
        sf_type: Type[Numeric],
    ) -> None:
        super().__init__(
            ab_dtype,
            acc_dtype,
            (16, 8, 64),
            sf_type,
            32,
        )

    def _make_trait(self, *, loc=None, ip=None, **kwargs) -> "MmaMXF4Trait":
        shape_mnk = _pack_shape(self.shape_mnk, loc=loc, ip=ip)
        ty = _cute_nvgpu_ir.MmaAtomSM120BlockScaledType.get(
            shape_mnk.type.attribute,
            32,
            False,
            self.ab_dtype.mlir_type,
            self.ab_dtype.mlir_type,
            self.acc_dtype.mlir_type,
            self.sf_type.mlir_type,
        )
        return MmaMXF4Trait(make_atom(ty, loc=loc, ip=ip))


class MmaMXF4Trait(MmaBlockScaledTrait):
    pass


#
# MXF4NVF4 MMA
#


@dataclass(frozen=True)
class MmaMXF4NVF4Op(MmaSM120BlockScaledOp):
    """
    MXF4NVF4 warp-level MMA Operation.

    See the `PTX documentation <https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-instructions-mma>`__.
    This Operation covers the instructions using the ``.e2m1`` qualifiers for the input operands.
    .kind           = {.kind::mxf4nvf4};
    .scale_vec_size = {.scale_vec::2X, .scale_vec::4X};
    .stype          = {.ue8m0, .ue4m3};
    """

    descriptive_name = "warp-level MXF4NVF4 MMA Operation"

    def __init__(
        self,
        ab_dtype: Type[Numeric],
        acc_dtype: Type[Numeric],
        sf_type: Type[Numeric],
    ) -> None:
        super().__init__(
            ab_dtype,
            acc_dtype,
            (16, 8, 64),
            sf_type,
            16,
        )

    def _make_trait(self, *, loc=None, ip=None, **kwargs) -> "MmaMXF4NVF4Trait":
        shape_mnk = _pack_shape(self.shape_mnk, loc=loc, ip=ip)
        ty = _cute_nvgpu_ir.MmaAtomSM120BlockScaledType.get(
            shape_mnk.type.attribute,
            16,
            False,
            self.ab_dtype.mlir_type,
            self.ab_dtype.mlir_type,
            self.acc_dtype.mlir_type,
            self.sf_type.mlir_type,
        )
        return MmaMXF4NVF4Trait(make_atom(ty, loc=loc, ip=ip))


class MmaMXF4NVF4Trait(MmaBlockScaledTrait):
    pass


def _normalize_scaled_operand(
    operand: Union[Tensor, List[Tensor], Tuple[Tensor, ...]],
    name: str,
) -> Tuple[Tensor, Tensor]:
    if not isinstance(operand, (list, tuple)) or len(operand) != 2:
        raise TypeError(f"`{name}` must be a two-tensor sequence `(fragment, scale)`")
    fragment, scale = operand
    if not isinstance(fragment, Tensor) or not isinstance(scale, Tensor):
        raise TypeError(f"`{name}` must contain only Tensor operands")
    return fragment, scale


def _require_rmem(tensor: Tensor, name: str) -> None:
    if tensor.memspace != cute.AddressSpace.rmem:
        raise ValueError(f"`{name}` must be register-resident")


def _require_static_size(actual, expected: int, name: str) -> None:
    if actual != expected:
        raise ValueError(f"`{name}` must have static size {expected}, but got {actual}")


def _validate_scale_fragment(
    scale: Tensor,
    name: str,
    dtype: Type[Numeric],
    logical_k: int,
    physical_count: int,
    *,
    loc=None,
    ip=None,
) -> Tensor:
    _require_rmem(scale, name)
    if scale.element_type != dtype:
        raise TypeError(f"`{name}` must have element type {dtype}")
    _require_static_size(cute.size(scale, loc=loc, ip=ip), logical_k, name)

    compact = cute.filter_zeros(scale, loc=loc, ip=ip)
    _require_static_size(
        cute.cosize(compact.layout, loc=loc, ip=ip),
        physical_count,
        f"compact `{name}`",
    )
    return compact


def _validate_sm120_block_scaled_atom(atom: cute.MmaAtom) -> MmaSM120BlockScaledOp:
    op = getattr(atom, "op", None)
    if not isinstance(op, MmaSM120BlockScaledOp):
        raise TypeError("`mma_unpack` expects an SM120 warp block-scaled MMA atom")

    if op.shape_mnk != (16, 8, 64):
        raise ValueError(
            f"SM120 block-scaled MMA shape must be (16, 8, 64), got {op.shape_mnk}"
        )

    if op.sf_vec_size == 16 and op.sf_type != Float8E4M3FN:
        raise ValueError("NVFP4 scale vector size 16 requires Float8E4M3FN scales")
    if op.sf_vec_size == 32 and op.sf_type != Float8E8M0FNU:
        raise ValueError("MXF4 scale vector size 32 requires Float8E8M0FNU scales")

    return op


def _validate_sm120_mxf4nvf4_atom(atom: cute.MmaAtom) -> MmaMXF4NVF4Op:
    op = _validate_sm120_block_scaled_atom(atom)
    if not isinstance(op, MmaMXF4NVF4Op):
        raise TypeError("SM120 FP4 shift helpers expect an MXF4NVF4 MMA atom")
    return op


def _sm120_fp4_shift(
    atom: cute.MmaAtom, tensor: Tensor, name: str, *, loc=None, ip=None
) -> None:
    _validate_sm120_mxf4nvf4_atom(atom)
    _require_rmem(tensor, name)

    int8_tensor = cute.recast_tensor(tensor, Int8, loc=loc, ip=ip)
    for i in range(cute.size(int8_tensor, loc=loc, ip=ip)):
        int8_tensor[i] = (int8_tensor[i] << 2).to(Int8, loc=loc, ip=ip)


@dsl_user_op
def sm120_fp4_shift_A(
    atom: cute.MmaAtom,
    tensor: Tensor,
    *,
    loc=None,
    ip=None,
) -> None:
    """
    Shift SM120 FP4 A operand registers from ldmatrix position to MMA position.

    SM120 ``ldmatrix`` ``b4x16_p64`` unpack places the FP4 code in the low
    nibble of each 8-bit container. ``MmaMXF4NVF4Op`` expects the code in the
    middle of the byte, so the backing registers must be shifted left by two.
    ``tensor`` may be an ldmatrix destination copy-view slice.
    """
    _sm120_fp4_shift(atom, tensor, "A tensor", loc=loc, ip=ip)


@dsl_user_op
def sm120_fp4_shift_B(
    atom: cute.MmaAtom,
    tensor: Tensor,
    *,
    loc=None,
    ip=None,
) -> None:
    """
    Shift SM120 FP4 B operand registers from ldmatrix position to MMA position.

    See ``sm120_fp4_shift_A`` for the bit-position details.
    """
    _sm120_fp4_shift(atom, tensor, "B tensor", loc=loc, ip=ip)


@dsl_user_op
def sm120_u8_broadcast_to_u32(x: Int32, *, loc=None, ip=None) -> Int32:
    """
    Broadcast the low 8 bits of ``x`` into all four bytes of a 32-bit register.
    """
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [Int32(x).ir_value(loc=loc, ip=ip)],
            "{\n\t.reg .u32 t;\n\tand.b32 t, $1, 255;\n\tmul.lo.u32 $0, t, 0x01010101;\n\t}",
            "=r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sm120_pack_u8_lownibbles_to_fp4x2_u32(
    lo: Int32, hi: Int32, *, loc=None, ip=None
) -> Int32:
    """
    Pack eight 8-bit containers into one FP4x2-per-byte register.

    Each source byte contributes its low nibble. Adjacent source bytes become
    the low and high nibbles of one destination byte.
    """
    return Int32(
        llvm.inline_asm(
            T.i32(),
            [
                Int32(lo).ir_value(loc=loc, ip=ip),
                Int32(hi).ir_value(loc=loc, ip=ip),
            ],
            """{\n\t
            .reg .u32 t, p;\n\t
            and.b32 $0, $1, 15;\n\t
            shr.u32 t, $1, 4;\n\t
            and.b32 t, t, 240;\n\t
            or.b32 $0, $0, t;\n\t
            shr.u32 t, $1, 8;\n\t
            and.b32 t, t, 3840;\n\t
            or.b32 $0, $0, t;\n\t
            shr.u32 t, $1, 12;\n\t
            and.b32 t, t, 61440;\n\t
            or.b32 $0, $0, t;\n\t
            and.b32 p, $2, 15;\n\t
            shr.u32 t, $2, 4;\n\t
            and.b32 t, t, 240;\n\t
            or.b32 p, p, t;\n\t
            shr.u32 t, $2, 8;\n\t
            and.b32 t, t, 3840;\n\t
            or.b32 p, p, t;\n\t
            shr.u32 t, $2, 12;\n\t
            and.b32 t, t, 61440;\n\t
            or.b32 p, p, t;\n\t
            shl.b32 p, p, 16;\n\t
            or.b32 $0, $0, p;\n\t
            }""",
            "=&r,r,r",
            has_side_effects=False,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sm120_ldmatrix_b4x16_p64_x1(src: Tensor, *, loc=None, ip=None) -> Int32:
    """
    Load one SM120 ``ldmatrix`` ``.b4x16_p64`` register from shared memory.

    ``src`` should be a per-thread source slice produced by
    ``make_tiled_copy_A/B(...).get_slice(tidx).partition_S(...)``.
    """
    if src.memspace != cute.AddressSpace.smem:
        raise ValueError("SM120 ldmatrix source must be shared-memory resident")

    src_ptr = cute.domain_offset(0, src, loc=loc, ip=ip).iterator
    if not isinstance(src_ptr, Pointer):
        raise TypeError("SM120 ldmatrix source must have a pointer iterator")

    return Int32(
        llvm.inline_asm(
            T.i32(),
            [src_ptr.toint(loc=loc, ip=ip).ir_value(loc=loc, ip=ip)],
            "ldmatrix.sync.aligned.m8n16.x1.shared.b8x16.b4x16_p64 {$0}, [$1];",
            "=r,r",
            has_side_effects=True,
            is_align_stack=False,
            asm_dialect=llvm.AsmDialect.AD_ATT,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sm120_mxf4nvf4_ldmatrix_A_regs(
    tiled_copy: Any,
    tidx: Int32,
    smem_view: Tensor,
    *,
    loc=None,
    ip=None,
) -> Tuple[Int32, Int32, Int32, Int32]:
    """
    Load and pack SM120 MXF4NVF4 A registers from padded ``b4x16_p64`` smem.

    ``smem_view`` must use the padded logical layout consumed by
    ``LdMatrix8x16x8bOp(unpack_bits=4)``.
    """
    src00 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((0, (0, 0)), smem_view, loc=loc, ip=ip)
    )
    src01 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((8, (0, 0)), smem_view, loc=loc, ip=ip)
    )
    src10 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((0, (0, 1)), smem_view, loc=loc, ip=ip)
    )
    src11 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((8, (0, 1)), smem_view, loc=loc, ip=ip)
    )
    src20 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((0, (0, 2)), smem_view, loc=loc, ip=ip)
    )
    src21 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((8, (0, 2)), smem_view, loc=loc, ip=ip)
    )
    src30 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((0, (0, 3)), smem_view, loc=loc, ip=ip)
    )
    src31 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((8, (0, 3)), smem_view, loc=loc, ip=ip)
    )

    return (
        sm120_pack_u8_lownibbles_to_fp4x2_u32(
            sm120_ldmatrix_b4x16_p64_x1(src00[None, None, 0], loc=loc, ip=ip),
            sm120_ldmatrix_b4x16_p64_x1(src01[None, None, 0], loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ),
        sm120_pack_u8_lownibbles_to_fp4x2_u32(
            sm120_ldmatrix_b4x16_p64_x1(src10[None, None, 0], loc=loc, ip=ip),
            sm120_ldmatrix_b4x16_p64_x1(src11[None, None, 0], loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ),
        sm120_pack_u8_lownibbles_to_fp4x2_u32(
            sm120_ldmatrix_b4x16_p64_x1(src20[None, None, 0], loc=loc, ip=ip),
            sm120_ldmatrix_b4x16_p64_x1(src21[None, None, 0], loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ),
        sm120_pack_u8_lownibbles_to_fp4x2_u32(
            sm120_ldmatrix_b4x16_p64_x1(src30[None, None, 0], loc=loc, ip=ip),
            sm120_ldmatrix_b4x16_p64_x1(src31[None, None, 0], loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ),
    )


@dsl_user_op
def sm120_mxf4nvf4_ldmatrix_B_regs(
    tiled_copy: Any,
    tidx: Int32,
    smem_view: Tensor,
    *,
    loc=None,
    ip=None,
) -> Tuple[Int32, Int32]:
    """
    Load and pack SM120 MXF4NVF4 B registers from padded ``b4x16_p64`` smem.
    """
    src0 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((0, (0, 0)), smem_view, loc=loc, ip=ip)
    )
    src1 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((0, (0, 1)), smem_view, loc=loc, ip=ip)
    )
    src2 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((0, (0, 2)), smem_view, loc=loc, ip=ip)
    )
    src3 = tiled_copy.get_slice(tidx).partition_S(
        cute.domain_offset((0, (0, 3)), smem_view, loc=loc, ip=ip)
    )

    return (
        sm120_pack_u8_lownibbles_to_fp4x2_u32(
            sm120_ldmatrix_b4x16_p64_x1(src0[None, None, 0], loc=loc, ip=ip),
            sm120_ldmatrix_b4x16_p64_x1(src1[None, None, 0], loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ),
        sm120_pack_u8_lownibbles_to_fp4x2_u32(
            sm120_ldmatrix_b4x16_p64_x1(src2[None, None, 0], loc=loc, ip=ip),
            sm120_ldmatrix_b4x16_p64_x1(src3[None, None, 0], loc=loc, ip=ip),
            loc=loc,
            ip=ip,
        ),
    )


@dsl_user_op
def sm120_mxf4nvf4_mma_ue4m3_inline_ptx(
    a0: Int32,
    a1: Int32,
    a2: Int32,
    a3: Int32,
    b0: Int32,
    b1: Int32,
    c0: Float32,
    c1: Float32,
    c2: Float32,
    c3: Float32,
    sfa0: Int32,
    sfb0: Int32,
    *,
    loc=None,
    ip=None,
) -> Tuple[Float32, Float32, Float32, Float32]:
    """
    Issue the SM120 MXF4NVF4 UE4M3 block-scaled MMA through inline PTX.

    This low-level helper accepts the native instruction registers directly:
    four A registers, two B registers, four F32 accumulators, and one compact
    E4M3 scale register for each operand. It is intended as an experimental
    escape hatch for paths that already own SM120 register packing.
    """
    ret = llvm.inline_asm(
        llvm.StructType.get_literal([T.f32(), T.f32(), T.f32(), T.f32()]),
        [
            Int32(a0).ir_value(loc=loc, ip=ip),
            Int32(a1).ir_value(loc=loc, ip=ip),
            Int32(a2).ir_value(loc=loc, ip=ip),
            Int32(a3).ir_value(loc=loc, ip=ip),
            Int32(b0).ir_value(loc=loc, ip=ip),
            Int32(b1).ir_value(loc=loc, ip=ip),
            Float32(c0).ir_value(loc=loc, ip=ip),
            Float32(c1).ir_value(loc=loc, ip=ip),
            Float32(c2).ir_value(loc=loc, ip=ip),
            Float32(c3).ir_value(loc=loc, ip=ip),
            Int32(sfa0).ir_value(loc=loc, ip=ip),
            Int32(sfb0).ir_value(loc=loc, ip=ip),
        ],
        """{\n\t
        .reg .u16 bidA, tidA, bidB, tidB;\n\t
        mov.u16 bidA, 0;\n\t
        mov.u16 tidA, 0;\n\t
        mov.u16 bidB, 0;\n\t
        mov.u16 tidB, 0;\n\t
        mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3
        {$0, $1, $2, $3},
        {$4, $5, $6, $7},
        {$8, $9},
        {$10, $11, $12, $13},
        {$14},
        {bidA, tidA},
        {$15},
        {bidB, tidB};\n\t
        }""",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f,r,r",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
    return (
        Float32(llvm.extractvalue(T.f32(), ret, [0], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), ret, [1], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), ret, [2], loc=loc, ip=ip)),
        Float32(llvm.extractvalue(T.f32(), ret, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def make_mxf4nvf4_sfa_layout(*, loc=None, ip=None) -> cute.Layout:
    """
    Return the per-thread SM120 MXF4NVF4 SFA register-fragment layout.

    The layout models 64 logical K scale entries and compacts them to four
    physical E4M3 scale elements with zero strides, matching vector size 16.
    """
    return cute.make_layout(((16, 4),), stride=((0, 1),), loc=loc, ip=ip)


@dsl_user_op
def make_mxf4nvf4_sfb_layout(*, loc=None, ip=None) -> cute.Layout:
    """
    Return the per-thread SM120 MXF4NVF4 SFB register-fragment layout.

    The layout models 64 logical K scale entries and compacts them to four
    physical E4M3 scale elements with zero strides, matching vector size 16.
    """
    return cute.make_layout(((16, 4),), stride=((0, 1),), loc=loc, ip=ip)


@dsl_user_op
def make_mxf4nvf4_sfa_fragment(
    dtype: Type[Numeric] = Float8E4M3FN, *, loc=None, ip=None
) -> Tensor:
    if dtype != Float8E4M3FN:
        raise TypeError("SM120 MXF4NVF4 SFA fragments require Float8E4M3FN")
    return cute.make_rmem_tensor(
        make_mxf4nvf4_sfa_layout(loc=loc, ip=ip), dtype, loc=loc, ip=ip
    )


@dsl_user_op
def make_mxf4nvf4_sfb_fragment(
    dtype: Type[Numeric] = Float8E4M3FN, *, loc=None, ip=None
) -> Tensor:
    if dtype != Float8E4M3FN:
        raise TypeError("SM120 MXF4NVF4 SFB fragments require Float8E4M3FN")
    return cute.make_rmem_tensor(
        make_mxf4nvf4_sfb_layout(loc=loc, ip=ip), dtype, loc=loc, ip=ip
    )


@dsl_user_op
def mma_unpack(
    atom: cute.MmaAtom,
    d: Tensor,
    a: Union[Tensor, List[Tensor], Tuple[Tensor, ...]],
    b: Union[Tensor, List[Tensor], Tuple[Tensor, ...]],
    c: Tensor,
    *,
    loc=None,
    ip=None,
) -> None:
    """
    SM120 warp block-scaled MMA helper mirroring C++ ``mma_unpack``.

    ``a`` and ``b`` must be ``(fragment, scale_fragment)`` pairs. Scale
    fragments are logical K-size tensors in register memory whose zero-stride
    filtered layouts compact to ``K / sf_vec_size`` physical scale elements.
    """
    op = _validate_sm120_block_scaled_atom(atom)
    a_fragment, sfa = _normalize_scaled_operand(a, "a")
    b_fragment, sfb = _normalize_scaled_operand(b, "b")

    _require_rmem(d, "d")
    _require_rmem(a_fragment, "a fragment")
    _require_rmem(b_fragment, "b fragment")
    _require_rmem(c, "c")

    logical_k = op.shape_mnk[2]
    physical_count = logical_k // op.sf_vec_size
    compact_sfa = _validate_scale_fragment(
        sfa, "sfa", op.sf_type, logical_k, physical_count, loc=loc, ip=ip
    )
    compact_sfb = _validate_scale_fragment(
        sfb, "sfb", op.sf_type, logical_k, physical_count, loc=loc, ip=ip
    )

    atom.set(Field.SFA, compact_sfa.iterator, loc=loc, ip=ip)
    atom.set(Field.SFB, compact_sfb.iterator, loc=loc, ip=ip)

    return _cute_ir.gemm(
        atom._unpack(loc=loc, ip=ip),
        d.value,
        [a_fragment.value],
        [b_fragment.value],
        c.value,
        loc=loc,
        ip=ip,
    )
