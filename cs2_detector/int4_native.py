"""Packed signed INT4 convolution primitives for the RTX 3080 (SM 86)."""

import ctypes
from pathlib import Path

import torch
from torch.nn import functional as F


def pack(codes):
    """Pack two signed codes per byte along the last dimension, low nibble first."""
    codes = codes.to(torch.uint8).bitwise_and(15)
    if codes.shape[-1] % 2:
        codes = F.pad(codes, (0, 1))
    return (codes[..., ::2] | (codes[..., 1::2] << 4)).contiguous()


def unpack(packed, channels):
    codes = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)[..., :channels]
    return (codes.to(torch.int8) ^ 8) - 8


def pack_weights(codes):
    """Pack OIHW weights after padding each output's reduction to 64 codes."""
    rows = codes.permute(0, 2, 3, 1).reshape(codes.shape[0], -1)
    return pack(F.pad(rows, (0, (-rows.shape[-1]) % 64)))


class NativeInt4:
    def __init__(self, library):
        self.library = ctypes.CDLL(str(Path(library).resolve()))
        self.convolve = self.library.cs2_int4_conv
        pointer, integer = ctypes.c_void_p, ctypes.c_int
        self.convolve.argtypes = [pointer] * 3 + [integer] * 9 + [pointer] * 3 + [integer, pointer]
        self.convolve.restype = integer

    def conv(
        self, activations, weights, *, inputs, kernel, stride=1, padding=0, groups=1,
        multipliers=None, biases=None, table=None, shift=24,
    ):
        """Use packed NHWC activations and return packed NHWC or raw INT32 accumulators."""
        if activations.ndim != 4 or weights.ndim != 2:
            raise ValueError("Expected packed NHWC activations and two-dimensional weight rows")
        batch, height, width, pitch = activations.shape
        outputs = weights.shape[0]
        if min(batch, height, width, inputs, outputs, kernel, stride) <= 0 or padding < 0:
            raise ValueError("Invalid convolution dimensions")
        if groups != 1 and (groups != inputs or groups != outputs):
            raise ValueError("Only dense and depthwise convolutions are supported")
        samples = kernel * kernel * (inputs // groups)
        if pitch != (inputs + 1) // 2 or weights.shape[1] != ((samples + 63) // 64) * 32:
            raise ValueError("Packed convolution dimensions do not match the kernel")
        if not activations.is_cuda or activations.dtype != torch.uint8 or weights.dtype != torch.uint8:
            raise ValueError("Packed activations and weights must be CUDA uint8")
        if weights.data_ptr() % 4 or (inputs % 8 == 0 and activations.data_ptr() % 4):
            raise ValueError("Packed CUDA buffers must be aligned to four bytes")
        output_height = (height + 2 * padding - kernel) // stride + 1
        output_width = (width + 2 * padding - kernel) // stride + 1
        if min(output_height, output_width) < 1:
            raise ValueError("Kernel exceeds padded input")
        packed_output = multipliers is not None
        if packed_output:
            if not 1 <= shift <= 55:
                raise ValueError("Requantization shift must be between 1 and 55")
            if multipliers.shape != (outputs,) or multipliers.dtype != torch.int32:
                raise ValueError("Expected an INT32 multiplier per output channel")
            if biases is None or biases.shape != (outputs,) or biases.dtype != torch.int64:
                raise ValueError("Expected an INT64 fixed-point bias per output channel")
            if table is not None and (table.shape != (256,) or table.dtype != torch.uint8):
                raise ValueError("Expected a lookup table of 256 packed codes")
        elif biases is not None or table is not None:
            raise ValueError("Biases and lookup tables require integer multipliers")
        buffers = (activations, weights, multipliers, biases, table)
        if any(
            tensor.device != activations.device or not tensor.is_contiguous()
            for tensor in buffers if tensor is not None
        ):
            raise ValueError("All inputs must be contiguous and reside on the same CUDA device")
        output = activations.new_empty(
            (batch, output_height, output_width, (outputs + 1) // 2 if packed_output else outputs),
            dtype=torch.uint8 if packed_output else torch.int32,
        )
        constants = [tensor.data_ptr() if tensor is not None else None for tensor in buffers[2:]]
        with torch.cuda.device(activations.device):
            stream = torch.cuda.current_stream()
            status = self.convolve(
                activations.data_ptr(), weights.data_ptr(), output.data_ptr(),
                batch, height, width, inputs, outputs, kernel, stride, padding, groups,
                *constants, shift, stream.cuda_stream,
            )
            if status:
                raise RuntimeError(f"Native INT4 convolution failed with CUDA error {status}")
            for tensor in buffers:
                if tensor is not None:
                    tensor.record_stream(stream)
        return output
