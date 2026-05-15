import argparse
import ctypes
import ctypes.util
import os
import sys
import traceback

os.environ.setdefault("CUTE_DSL_ARCH", "sm_120a")

import torch

import cutlass.cute as cute
from cutlass import utils
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.runtime import from_dlpack


_CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B = 14
_CU_TENSOR_MAP_INTERLEAVE_NONE = 0
_CU_TENSOR_MAP_SWIZZLE_128B = 3
_CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2
_CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0


class _CUtensorMap(ctypes.Structure):
    _fields_ = [("opaque", ctypes.c_ulonglong * 16)]


def _new_aligned_tensormap_storage():
    raw = (ctypes.c_ubyte * (ctypes.sizeof(_CUtensorMap) + 63))()
    address = (ctypes.addressof(raw) + 63) & ~63
    ptr = ctypes.cast(address, ctypes.POINTER(_CUtensorMap))
    return raw, address, ptr


def _cuda_driver_tensormap_bytes(global_address):
    libcuda = ctypes.CDLL(ctypes.util.find_library("cuda") or "libcuda.so.1")
    assert libcuda.cuInit(0) == 0

    encode = libcuda.cuTensorMapEncodeTiled
    encode.argtypes = [
        ctypes.POINTER(_CUtensorMap),
        ctypes.c_int,
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_ulonglong),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.POINTER(ctypes.c_uint),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
    ]
    encode.restype = ctypes.c_int

    _raw, address, tensor_map = _new_aligned_tensormap_storage()
    result = encode(
        tensor_map,
        _CU_TENSOR_MAP_DATA_TYPE_16U4_ALIGN16B,
        3,
        ctypes.c_void_p(global_address),
        (ctypes.c_ulonglong * 3)(128, 128, 1),
        (ctypes.c_ulonglong * 2)(64, 8192),
        (ctypes.c_uint * 3)(128, 128, 1),
        (ctypes.c_uint * 3)(1, 1, 1),
        _CU_TENSOR_MAP_INTERLEAVE_NONE,
        _CU_TENSOR_MAP_SWIZZLE_128B,
        _CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        _CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    assert result == 0
    return bytes(ctypes.string_at(address, ctypes.sizeof(_CUtensorMap)))


@cute.kernel
def _copy_lowered_tma_descriptor_kernel(src: cute.Tensor, dst: cute.Tensor):
    smem_layout = cute.make_layout((128, 128), stride=(128, 1))
    tma_atom, _ = cpasync.make_tiled_tma_atom(
        cpasync.CopyBulkTensorTileG2SOp(),
        src,
        smem_layout,
        (128, 128),
    )

    manager = utils.TensorMapManager(utils.TensorMapUpdateMode.GMEM, 128)
    dst_ptr = manager.get_tensormap_ptr(dst.iterator)
    cpasync.copy_tensormap(tma_atom, dst_ptr)


@cute.jit
def _copy_lowered_tma_descriptor(src: cute.Tensor, dst: cute.Tensor):
    _copy_lowered_tma_descriptor_kernel(src, dst).launch(
        grid=[1, 1, 1],
        block=[1, 1, 1],
    )


def _make_fp4_tensor():
    assert torch.cuda.is_available()
    assert hasattr(torch, "float4_e2m1fn_x2")
    fp4_storage = torch.empty((128, 64), device="cuda", dtype=torch.uint8)
    return fp4_storage.view(torch.float4_e2m1fn_x2)


def _cute_lowered_tensormap_bytes(fp4_tensor):
    native_desc = torch.zeros((128,), device="cuda", dtype=torch.uint8)
    src_cute = from_dlpack(fp4_tensor, assumed_align=32)
    dst_cute = from_dlpack(native_desc, assumed_align=128)

    compiled = cute.compile(_copy_lowered_tma_descriptor, src_cute, dst_cute)
    compiled(src_cute, dst_cute)
    torch.cuda.synchronize()
    return bytes(native_desc.cpu().tolist())


def _format_descriptor_diffs(cute_dsl, cuda_driver):
    diffs = [
        (offset, cute_byte, driver_byte)
        for offset, (cute_byte, driver_byte) in enumerate(zip(cute_dsl, cuda_driver))
        if cute_byte != driver_byte
    ]
    lines = [
        f"differing offsets: {[offset for offset, _, _ in diffs]}",
        "offset  cute_dsl  cuda_driver",
    ]
    lines.extend(
        f"{offset:>6}  0x{cute_byte:02x}      0x{driver_byte:02x}"
        for offset, cute_byte, driver_byte in diffs
    )
    return "\n".join(lines)


def _descriptor_mismatch_repro():
    fp4_tensor = _make_fp4_tensor()
    cute_dsl = _cute_lowered_tensormap_bytes(fp4_tensor)
    cuda_driver = _cuda_driver_tensormap_bytes(fp4_tensor.data_ptr())

    diff_report = _format_descriptor_diffs(cute_dsl, cuda_driver)
    print(diff_report)
    if cute_dsl == cuda_driver:
        print("descriptor bytes match")
        return 0
    return 1


def _copy_tma_desc_lowering_repro():
    try:
        _cute_lowered_tensormap_bytes(_make_fp4_tensor())
    except Exception:
        print("CuTeDSL TMA descriptor lowering failed:")
        traceback.print_exc()
        return 1

    print("CuTeDSL TMA descriptor lowering succeeded")
    return 0


def _parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "SM120 CuTeDSL TMA descriptor lowering repros. Run in a CUDA-enabled "
            "environment with CUTE_DSL_ARCH=sm_120a."
        ),
        epilog="""\
Reviewer setup examples:

  # 4.5.0.dev1 editable checkout with matching runtime wheels
  python -m pip install -e python/CuTeDSL
  python -m pip install -U nvidia-cutlass-dsl-libs-base==4.5.0 nvidia-cutlass-dsl-libs-cu13==4.5.0
  CUTE_DSL_ARCH=sm_120a python sm120_tma_descriptor_lowering_repro.py --repro descriptor-mismatch

  # 4.4.2 released packages
  python -m pip install -U nvidia-cutlass-dsl==4.4.2 nvidia-cutlass-dsl-libs-base==4.4.2 nvidia-cutlass-dsl-libs-cu13==4.4.2
  CUTE_DSL_ARCH=sm_120a python sm120_tma_descriptor_lowering_repro.py --repro copy-tma-desc-lowering
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--repro",
        choices=("descriptor-mismatch", "copy-tma-desc-lowering"),
        required=True,
        help=(
            "Use descriptor-mismatch with 4.5.0.dev1/4.5.0 runtime; use "
            "copy-tma-desc-lowering with 4.4.2."
        ),
    )
    return parser.parse_args()


def main():
    args = _parse_args()
    if args.repro == "descriptor-mismatch":
        return _descriptor_mismatch_repro()
    if args.repro == "copy-tma-desc-lowering":
        return _copy_tma_desc_lowering_repro()
    raise AssertionError(args.repro)


if __name__ == "__main__":
    sys.exit(main())
