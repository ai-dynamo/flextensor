# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lazy, version-pinned nvCOMP 6 ANS ABI; no system-library fallback."""

from __future__ import annotations

import ctypes as ct
import logging
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, distribution
from typing import Any, ClassVar

LOGGER = logging.getLogger(__name__)
_WHEEL_VERSION = "6.0.0.12"
_CUDA_VARIANTS = {"nvidia-libnvcomp-cu12": 12, "nvidia-libnvcomp-cu13": 13}


class NvcompError(RuntimeError):
    """An unqualified library or failed native operation; never a fallback signal."""


def _installed_package() -> tuple[str, str, str]:
    """Resolve one pinned wheel to its package name, version and native library path."""
    installed = []
    for name in _CUDA_VARIANTS:
        try:
            installed.append((name, distribution(name)))
        except PackageNotFoundError:
            continue
    if not installed:
        raise NvcompError(
            "Install one optional compression dependency: "
            "nvidia-libnvcomp-cu12==6.0.0.12 or nvidia-libnvcomp-cu13==6.0.0.12"
        )
    if len(installed) != 1:
        raise NvcompError(
            "Both nvidia-libnvcomp-cu12 and nvidia-libnvcomp-cu13 are installed; they share nvidia/libnvcomp files. "
            "Use a clean environment with exactly one variant, not both"
        )
    name, package = installed[0]
    version = package.version
    if version != _WHEEL_VERSION:
        raise NvcompError(f"Unqualified nvCOMP wheel: {name}=={version}; expected {_WHEEL_VERSION}")
    # Even stdlib discovery can return an importlib_metadata backport object.
    # Keep provider-specific classes inside this runtime-checked boundary.
    return name, version, str(package.locate_file("nvidia/libnvcomp/lib64/libnvcomp.so.6"))


class _EncodeOptions(ct.Structure):
    _fields_: ClassVar = [
        ("algorithm", ct.c_int),
        ("data_type", ct.c_int),
        ("max_sub_chunk_count", ct.c_uint8),
        ("states_per_lane", ct.c_uint8),
        ("histogram_reduction_log2", ct.c_uint8),
        ("reserved", ct.c_char * 53),
    ]


class _DecodeOptions(ct.Structure):
    _fields_: ClassVar = [
        ("backend", ct.c_int),
        ("data_type", ct.c_int),
        ("max_sub_chunk_count", ct.c_uint8),
        ("states_per_lane", ct.c_uint8),
        ("skip_validate", ct.c_uint8),
        ("reserved", ct.c_char * 53),
    ]


class _Alignments(ct.Structure):
    _fields_: ClassVar = [("input", ct.c_size_t), ("output", ct.c_size_t), ("temp", ct.c_size_t)]


class _Properties(ct.Structure):
    _fields_: ClassVar = [("version", ct.c_uint32), ("cudart_version", ct.c_uint32)]


def native_options() -> tuple[_EncodeOptions, _DecodeOptions]:
    """Return fresh encode/decode FP8 E4M3 / max-32 hints; never cast model values.

    Zero defaults select two encode states, inferred decode states, an exact
    histogram and enabled validation. Reserved bytes stay zero for the pinned v6 ABI.
    """
    encode, decode = _EncodeOptions(), _DecodeOptions()
    for options in (encode, decode):
        options.data_type = 9
        options.max_sub_chunk_count = 32
    return encode, decode


@dataclass(frozen=True)
class Alignment:
    input: int
    output: int
    temp: int


@dataclass(frozen=True)
class AnsRequirements:
    max_output_chunk_bytes: int
    encode_temp_bytes: int
    decode_temp_bytes: int
    encode_alignment: Alignment
    decode_alignment: Alignment


class AnsLibrary:
    """Retain the exact approved wheel/library while buffers or graphs use its code."""

    _encode_alignment: Any
    _decode_alignment: Any
    _encode_temp: Any
    _decode_temp: Any

    def __init__(self) -> None:
        if ct.sizeof(ct.c_void_p) != 8 or ct.sizeof(ct.c_size_t) != 8:
            raise NvcompError("ANS requires a 64-bit pointer/size_t ABI")
        if (
            any(
                ct.sizeof(options) != 64 or options.reserved.offset != 11
                for options in (_EncodeOptions, _DecodeOptions)
            )
            or ct.sizeof(_Alignments) != 24
        ):
            raise NvcompError("Unexpected nvCOMP 6 ANS structure layout")
        self.package_name, self.package_version, self.path = _installed_package()
        try:
            self._lib = ct.CDLL(self.path)
            properties_fn = self._function("nvcompGetProperties", [ct.POINTER(_Properties)])
            self._status_string = self._function("nvcompGetStatusString", [ct.c_int], ct.c_char_p)
            properties = _Properties()
            self.check(properties_fn(ct.byref(properties)), "nvcompGetProperties")
            self.version, self.cudart_version = int(properties.version), int(properties.cudart_version)
            expected_cuda = _CUDA_VARIANTS[self.package_name]
            if self.version != 6000 or self.cudart_version // 1000 != expected_cuda:
                raise NvcompError(
                    f"Unqualified native nvCOMP/CUDA: {self.version}/{self.cudart_version}; "
                    f"{self.package_name} requires nvCOMP 6000 / CUDA {expected_cuda}"
                )
            self._bind()
        except (OSError, AttributeError) as error:
            raise NvcompError(f"Cannot bind approved ANS library {self.path}: {error}") from error
        LOGGER.info(
            "CPU-ANS library package=%s wheel=%s native=%d cudart=%d path=%s",
            self.package_name,
            self.package_version,
            self.version,
            self.cudart_version,
            self.path,
        )

    def _function(self, name: str, arguments: list[Any], result: Any = ct.c_int) -> Any:
        function = getattr(self._lib, name)
        function.argtypes, function.restype = arguments, result
        return function

    def _bind(self) -> None:
        pointer, size, size_out = ct.c_void_p, ct.c_size_t, ct.POINTER(ct.c_size_t)
        for direction, options in (("Compress", _EncodeOptions), ("Decompress", _DecodeOptions)):
            alignment = self._function(
                f"nvcompBatchedANS{direction}GetRequiredAlignments", [options, ct.POINTER(_Alignments)]
            )
            temporary = self._function(
                f"nvcompBatchedANS{direction}GetTempSize", [size, size, options, size_out, size, pointer]
            )
            setattr(self, "_encode_alignment" if direction == "Compress" else "_decode_alignment", alignment)
            setattr(self, "_encode_temp" if direction == "Compress" else "_decode_temp", temporary)
        self._max_output = self._function(
            "nvcompBatchedANSCompressGetMaxOutputChunkSize", [size, _EncodeOptions, size_out]
        )
        self._encode = self._function(
            "nvcompBatchedANSCompressAsync",
            [pointer, pointer, size, size, pointer, size, pointer, pointer, _EncodeOptions, pointer, pointer],
        )
        self._decode = self._function(
            "nvcompBatchedANSDecompressAsync",
            [pointer, pointer, pointer, pointer, size, pointer, size, pointer, _DecodeOptions, pointer, pointer],
        )

    def check(self, status: int, operation: str) -> None:
        """Check immediate native return codes or synchronized chunk statuses."""
        if status:
            detail = self._status_string(status)
            text = detail.decode("utf-8", errors="replace") if detail else "unknown status"
            raise NvcompError(f"{operation}: {status} ({text})")

    def requirements(self, num_chunks: int, chunk_bytes: int, *, stream: int) -> AnsRequirements:
        """Query the exact batch geometry on its execution stream, including short tails."""
        if type(num_chunks) is not int or not 0 < num_chunks <= (1 << 63) - 1:
            raise ValueError("ANS chunk count must be a positive int64")
        if type(chunk_bytes) is not int or not 0 < chunk_bytes <= 1 << 24:
            raise ValueError("ANS chunks must contain 1..16777216 bytes")
        if num_chunks * chunk_bytes > (1 << 63) - 1:
            raise ValueError("ANS total chunk bytes overflow")
        if type(stream) is not int or not 0 <= stream < 1 << 64:
            raise ValueError("ANS stream must be a CUDA stream pointer")
        encode, decode = native_options()
        ea, da = _Alignments(), _Alignments()
        output, et, dt = ct.c_size_t(), ct.c_size_t(), ct.c_size_t()
        self.check(self._encode_alignment(encode, ct.byref(ea)), "ANS encode alignment")
        self.check(self._decode_alignment(decode, ct.byref(da)), "ANS decode alignment")
        self.check(self._max_output(chunk_bytes, encode, ct.byref(output)), "ANS maximum output")
        total = num_chunks * chunk_bytes
        self.check(
            self._encode_temp(num_chunks, chunk_bytes, encode, ct.byref(et), total, stream), "ANS encode workspace"
        )
        self.check(
            self._decode_temp(num_chunks, chunk_bytes, decode, ct.byref(dt), total, stream), "ANS decode workspace"
        )
        if not 0 < output.value <= 1 << 25:
            raise NvcompError("Native ANS output bound exceeds decoder limits")
        for alignment in (ea, da):
            if any(n <= 0 or n & (n - 1) for n in (alignment.input, alignment.output, alignment.temp)):
                raise NvcompError("Invalid native ANS alignment")
        return AnsRequirements(
            output.value,
            et.value,
            dt.value,
            Alignment(ea.input, ea.output, ea.temp),
            Alignment(da.input, da.output, da.temp),
        )
