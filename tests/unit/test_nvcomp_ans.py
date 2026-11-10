# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only wheel selection, ABI, fixed hints and native requirement checks."""

from __future__ import annotations

import ctypes as ct
import struct
from contextlib import contextmanager, nullcontext
from importlib.metadata import PackageNotFoundError, PathDistribution
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
import torch
from beartype import beartype
from beartype.roar import BeartypeCallHintParamViolation

from flextensor.collectors import LayerStatistics, TensorStatistics
from flextensor.compression import nvcomp_ans
from flextensor.compression.binding import ByteRange
from flextensor.compression.codec import CHUNK_BYTES, AnsMetadata, DecodeFootprint, codec_gpu_bytes
from flextensor.compression.nvcomp_ans import Alignment, AnsLibrary, AnsRequirements, NvcompError
from flextensor.compression.ratio_estimator import NvcompChunkSizer
from flextensor.config import OffloadConfig
from flextensor.offload_state_builder import OffloadStateBuildError, _ans_codec_reserve
from flextensor.tensor_manager import TensorManager

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator
    from pathlib import Path


# Independent of the production constructor: nvCOMP 6 FP8 E4M3 / max-32, all other fields zero.
_NATIVE_OPTIONS = struct.pack("=iiBBB53x", 0, 9, 32, 0, 0)


def _query_result(value: ct.Structure | ct.c_size_t, output_index: int) -> Mock:
    def write_result(*arguments: Any) -> int:
        ct.memmove(arguments[output_index], ct.byref(value), ct.sizeof(value))
        return 0

    return Mock(side_effect=write_result)


@pytest.fixture
def query_library() -> AnsLibrary:
    """Supply native query results without loading a library or touching CUDA."""
    library = AnsLibrary.__new__(AnsLibrary)
    library._status_string = Mock(return_value=b"native test error")
    library._encode_alignment = _query_result(nvcomp_ans._Alignments(8, 16, 256), 1)
    library._decode_alignment = _query_result(nvcomp_ans._Alignments(16, 8, 128), 1)
    library._max_output = _query_result(ct.c_size_t((1 << 20) + 9), 2)
    library._encode_temp = _query_result(ct.c_size_t(100), 3)
    library._decode_temp = _query_result(ct.c_size_t(200), 3)
    return library


@pytest.mark.parametrize(
    "index,options_type,first_field,last_field",
    [
        (0, nvcomp_ans._EncodeOptions, "algorithm", "histogram_reduction_log2"),
        (1, nvcomp_ans._DecodeOptions, "backend", "skip_validate"),
    ],
)
def test_native_options_have_exact_abi_and_independent_storage(
    index: int, options_type: type[ct.Structure], first_field: str, last_field: str
) -> None:
    first, second = nvcomp_ans.native_options()[index], nvcomp_ans.native_options()[index]
    assert type(first) is options_type and ct.sizeof(first) == 64
    fields = (first_field, "data_type", "max_sub_chunk_count", "states_per_lane", last_field, "reserved")
    assert tuple(getattr(options_type, name).offset for name in fields) == (0, 4, 8, 9, 10, 11)
    assert bytes(first) == bytes(second) == _NATIVE_OPTIONS
    setattr(first, first_field, 1)
    first.data_type = 0
    first.max_sub_chunk_count = 4
    first.states_per_lane = 1
    setattr(first, last_field, 1)
    first.reserved = b"changed"
    assert bytes(second) == bytes(nvcomp_ans.native_options()[index]) == _NATIVE_OPTIONS


@pytest.mark.parametrize("override", [{"dtype": "byte"}, {"max_sub_chunk_count": 64}])
def test_native_options_reject_overrides(override: dict[str, object]) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        nvcomp_ans.native_options(**override)


@pytest.mark.parametrize("stream", [0, 0x123456789ABC])
@pytest.mark.parametrize("num_chunks,chunk_bytes", [(1, 1), (3, 257), (64, 1 << 20), (1, 1 << 24), ((1 << 63) - 1, 1)])
def test_requirements_use_fixed_hints_and_exact_geometry(
    query_library: AnsLibrary, num_chunks: int, chunk_bytes: int, stream: int
) -> None:
    assert query_library.requirements(num_chunks, chunk_bytes, stream=stream) == AnsRequirements(
        (1 << 20) + 9, 100, 200, Alignment(8, 16, 256), Alignment(16, 8, 128)
    )
    for query in (query_library._encode_alignment, query_library._decode_alignment):
        assert bytes(query.call_args.args[0]) == _NATIVE_OPTIONS
    assert query_library._max_output.call_args.args[0] == chunk_bytes
    assert bytes(query_library._max_output.call_args.args[1]) == _NATIVE_OPTIONS
    for query in (query_library._encode_temp, query_library._decode_temp):
        assert query.call_args.args[:2] == (num_chunks, chunk_bytes)
        assert bytes(query.call_args.args[2]) == _NATIVE_OPTIONS
        assert query.call_args.args[4:] == (num_chunks * chunk_bytes, stream)
    assert type(query_library._encode_temp.call_args.args[2]) is nvcomp_ans._EncodeOptions
    assert type(query_library._decode_temp.call_args.args[2]) is nvcomp_ans._DecodeOptions


@pytest.mark.parametrize("stream", [0, 0x123456789ABC])
def test_codec_planning_footprints_use_execution_stream(query_library: AnsLibrary, stream: int) -> None:
    metadata = AnsMetadata(CHUNK_BYTES, 512, (ByteRange(0, 512),), 16)
    reserve = codec_gpu_bytes(query_library, 2 << 20, [CHUNK_BYTES + 1], stream=stream)
    footprint = DecodeFootprint.of(query_library, metadata, 2 << 20, stream=stream)

    assert reserve == 4_194_596
    assert footprint == DecodeFootprint(staging=512, workspace=200, chunks=1)
    assert footprint.gpu_bytes == 760
    for query in (query_library._encode_temp, query_library._decode_temp):
        assert [call.args[:2] for call in query.call_args_list] == [
            (1, CHUNK_BYTES),
            (1, CHUNK_BYTES),
            (2, CHUNK_BYTES),
            (1, CHUNK_BYTES),
        ]
        assert all(call.args[-1] == stream for call in query.call_args_list)


def test_ratio_sampler_queries_its_stream_before_allocating(
    query_library: AnsLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda *_: nullcontext())
    for pointer in (123, 456):
        stream.cuda_stream = pointer
        sizer = NvcompChunkSizer(query_library, stream, batch_chunks=2)
        assert sizer.stride == CHUNK_BYTES + 16
        assert sizer.encoded.numel() == 2 * (CHUNK_BYTES + 16)
        assert sizer.workspace.numel() == 100
        assert sizer.tables.numel() == 8 and sizer.statuses.numel() == 2
        for query in (query_library._encode_temp, query_library._decode_temp):
            assert query.call_args.args[:2] == (2, CHUNK_BYTES)
            assert query.call_args.args[-1] == pointer

    query_library._encode_temp.side_effect = None
    query_library._encode_temp.return_value = 7
    allocate = Mock(side_effect=AssertionError("allocation preceded native preflight"))
    monkeypatch.setattr(torch, "empty", allocate)
    with pytest.raises(NvcompError, match="ANS encode workspace: 7"):
        NvcompChunkSizer(query_library, stream, batch_chunks=2)
    allocate.assert_not_called()


def test_codec_reservation_uses_target_device_and_recovers_after_query_failure(
    query_library: AnsLibrary, monkeypatch: pytest.MonkeyPatch
) -> None:
    target, active = torch.device("cuda:1"), torch.device("cuda:0")
    ambient = active
    pointer = 123

    @contextmanager
    def device_context(device: torch.device) -> Iterator[None]:
        nonlocal active
        previous, active = active, device
        try:
            yield
        finally:
            active = previous

    def current_stream(device: torch.device) -> SimpleNamespace:
        assert device == active == target
        return SimpleNamespace(cuda_stream=pointer)

    monkeypatch.setattr(torch.cuda, "device", device_context)
    monkeypatch.setattr(torch.cuda, "current_stream", current_stream)
    monkeypatch.setattr(nvcomp_ans, "AnsLibrary", lambda: query_library)
    config = OffloadConfig(cpu_ans_enabled=True, ans_buffer_bytes=2 << 20)
    stats = [
        LayerStatistics(
            label="a",
            duration=1.0,
            tensors=[TensorStatistics(tensor_id=1, name="a.weight", size_bytes=CHUNK_BYTES + 1, load_time_ms=0.1)],
        )
    ]
    manager = TensorManager.__new__(TensorManager)
    manager.cpu_ans_enabled, manager.ans_buffer_bytes = True, config.ans_buffer_bytes
    manager.device_gpu, manager.stats = target, stats
    query = query_library._encode_temp
    native_result = query.side_effect
    for pointer in (123, 456):
        assert manager._reserve_ans_codec(2 << 30) == (2 << 30) - 4_194_596
        assert _ans_codec_reserve(config, stats, target) == 4_194_596
        assert active == ambient
        assert query.call_args.args[-1] == pointer
        query.side_effect, query.return_value = None, 7
        with pytest.raises(NvcompError, match="ANS encode workspace: 7"):
            manager._reserve_ans_codec(2 << 30)
        assert active == ambient
        with pytest.raises(
            OffloadStateBuildError, match=r"CPU-ANS codec footprint unavailable.*ANS encode workspace: 7"
        ):
            _ans_codec_reserve(config, stats, target)
        assert active == ambient
        query.side_effect = native_result


@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
def test_requirements_reject_options(query_library: AnsLibrary, keyword: bool) -> None:
    options = nvcomp_ans._EncodeOptions()
    with pytest.raises(TypeError, match="unexpected keyword argument" if keyword else "positional"):
        if keyword:
            query_library.requirements(1, 257, stream=0, options=options)
        else:
            query_library.requirements(1, 257, options, stream=0)
    query_library._encode_alignment.assert_not_called()


@pytest.mark.parametrize("stream", [-1, 1 << 64, True, 1.0, None])
def test_invalid_stream_rejected_before_native_queries(query_library: AnsLibrary, stream: object) -> None:
    with pytest.raises((ValueError, BeartypeCallHintParamViolation)):
        query_library.requirements(1, 257, stream=stream)
    query_library._encode_alignment.assert_not_called()


def test_requirements_need_explicit_stream(query_library: AnsLibrary) -> None:
    with pytest.raises(TypeError, match="stream"):
        query_library.requirements(1, 257)
    query_library._encode_alignment.assert_not_called()


@pytest.mark.parametrize(
    "num_chunks,chunk_bytes",
    [
        (0, 1),
        (-1, 1),
        (1 << 63, 1),
        (True, 1),
        (1.0, 1),
        ("1", 1),
        (None, 1),
        (1, 0),
        (1, -1),
        (1, (1 << 24) + 1),
        (1, True),
        (1, 1.0),
        (1, "1"),
        (1, None),
        (1 << 62, 2),
    ],
)
def test_invalid_geometry_rejected_before_native_queries(
    query_library: AnsLibrary, num_chunks: object, chunk_bytes: object
) -> None:
    with pytest.raises((ValueError, BeartypeCallHintParamViolation)):
        query_library.requirements(num_chunks, chunk_bytes, stream=0)
    for name in ("_encode_alignment", "_decode_alignment", "_max_output", "_encode_temp", "_decode_temp"):
        getattr(query_library, name).assert_not_called()


@pytest.mark.parametrize(
    "name,operation",
    [
        ("_encode_alignment", "encode alignment"),
        ("_decode_alignment", "decode alignment"),
        ("_max_output", "maximum output"),
        ("_encode_temp", "encode workspace"),
        ("_decode_temp", "decode workspace"),
    ],
)
def test_requirements_check_every_native_return(query_library: AnsLibrary, name: str, operation: str) -> None:
    query = getattr(query_library, name)
    query.side_effect, query.return_value = None, 7
    with pytest.raises(NvcompError, match=f"ANS {operation}: 7 \\(native test error\\)"):
        query_library.requirements(1, 257, stream=0)


@pytest.mark.parametrize("output_bytes", [0, (1 << 25) + 1])
def test_requirements_reject_invalid_native_output_bound(query_library: AnsLibrary, output_bytes: int) -> None:
    query_library._max_output = _query_result(ct.c_size_t(output_bytes), 2)
    with pytest.raises(NvcompError, match="output bound exceeds decoder limits"):
        query_library.requirements(1, 257, stream=0)


@pytest.mark.parametrize("direction", ["encode", "decode"])
@pytest.mark.parametrize("field", ["input", "output", "temp"])
@pytest.mark.parametrize("alignment", [0, 3])
def test_requirements_reject_invalid_native_alignment(
    query_library: AnsLibrary, direction: str, field: str, alignment: int
) -> None:
    result = nvcomp_ans._Alignments(8, 8, 256)
    setattr(result, field, alignment)
    setattr(query_library, f"_{direction}_alignment", _query_result(result, 1))
    with pytest.raises(NvcompError, match="Invalid native ANS alignment"):
        query_library.requirements(1, 257, stream=0)


@pytest.fixture(params=["stdlib", "backport-style"])
def packages(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, request: pytest.FixtureRequest
) -> Callable[[dict[str, str]], Mock]:
    """Exercise both concrete and unrelated metadata providers with runtime checks."""
    monkeypatch.setattr(nvcomp_ans, "_installed_package", beartype(nvcomp_ans._installed_package))

    def install(versions: dict[str, str]) -> Mock:
        installed = {}
        for name, version in versions.items():
            metadata = tmp_path / name / f"{name.replace('-', '_')}-{version}.dist-info"
            metadata.mkdir(parents=True)
            (metadata / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n")
            package = PathDistribution(metadata)
            # Backport distributions expose the same API but do not inherit the
            # stdlib class. Do not spoof that inheritance with Mock(spec=...).
            installed[name] = (
                package
                if request.param == "stdlib"
                else SimpleNamespace(version=package.version, locate_file=package.locate_file)
            )

        def lookup(name: str) -> object:
            if name not in installed:
                raise PackageNotFoundError(name)
            return installed[name]

        lookup_mock = Mock(side_effect=lookup)
        monkeypatch.setattr(nvcomp_ans, "distribution", lookup_mock)
        return lookup_mock

    return install


def _native(monkeypatch: pytest.MonkeyPatch, version: int, cudart: int) -> tuple[SimpleNamespace, Mock]:
    def properties(pointer: Any) -> int:
        result = ct.cast(pointer, ct.POINTER(nvcomp_ans._Properties)).contents
        result.version, result.cudart_version = version, cudart
        return 0

    library = SimpleNamespace(
        nvcompGetProperties=Mock(side_effect=properties),
        nvcompGetStatusString=Mock(return_value=b"native test error"),
        nvcompBatchedANSCompressGetMaxOutputChunkSize=Mock(return_value=0),
    )
    for direction in ("Compress", "Decompress"):
        for suffix in ("GetRequiredAlignments", "GetTempSize", "Async"):
            setattr(library, f"nvcompBatchedANS{direction}{suffix}", Mock(return_value=0))
    load = Mock(return_value=library)
    monkeypatch.setattr(nvcomp_ans.ct, "CDLL", load)
    return library, load


@pytest.mark.parametrize("cuda_major,cudart", [(12, 12090), (13, 13040)])
def test_each_variant_binds_its_own_pinned_library(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    packages: Callable[[dict[str, str]], Mock],
    cuda_major: int,
    cudart: int,
) -> None:
    name = f"nvidia-libnvcomp-cu{cuda_major}"
    lookup = packages({name: "6.0.0.12"})
    native, load = _native(monkeypatch, 6000, cudart)
    library = AnsLibrary()
    assert library.package_name == name and library.package_version == "6.0.0.12"
    assert library.version == 6000 and library.cudart_version == cudart
    assert library.path == str(tmp_path / name / "nvidia/libnvcomp/lib64/libnvcomp.so.6")
    assert [call.args[0] for call in lookup.call_args_list] == ["nvidia-libnvcomp-cu12", "nvidia-libnvcomp-cu13"]
    load.assert_called_once_with(library.path)
    assert library._encode is native.nvcompBatchedANSCompressAsync
    assert library._decode is native.nvcompBatchedANSDecompressAsync
    assert library._encode.restype is ct.c_int and len(library._encode.argtypes) == 11
    assert library._decode.restype is ct.c_int and len(library._decode.argtypes) == 11
    assert library._encode.argtypes[8] is nvcomp_ans._EncodeOptions
    assert library._decode.argtypes[8] is nvcomp_ans._DecodeOptions
    for function, options in (
        (library._encode_temp, nvcomp_ans._EncodeOptions),
        (library._decode_temp, nvcomp_ans._DecodeOptions),
    ):
        assert function.argtypes == [
            ct.c_size_t,
            ct.c_size_t,
            options,
            ct.POINTER(ct.c_size_t),
            ct.c_size_t,
            ct.c_void_p,
        ]


def test_no_wheel_is_actionable_and_never_searches_system_libraries(
    monkeypatch: pytest.MonkeyPatch, packages: Callable[[dict[str, str]], Mock]
) -> None:
    packages({})
    _, load = _native(monkeypatch, 6000, 13040)
    with pytest.raises(NvcompError, match=r"nvidia-libnvcomp-cu12==6\.0\.0\.12 or nvidia-libnvcomp-cu13==6\.0\.0\.12"):
        AnsLibrary()
    load.assert_not_called()


@pytest.mark.parametrize("cu13_version", ["6.0.0.12", "6.0.0.13"])
def test_coinstalled_variants_rejected_before_loading_shared_path(
    monkeypatch: pytest.MonkeyPatch, packages: Callable[[dict[str, str]], Mock], cu13_version: str
) -> None:
    packages({"nvidia-libnvcomp-cu12": "6.0.0.12", "nvidia-libnvcomp-cu13": cu13_version})
    _, load = _native(monkeypatch, 6000, 13040)
    with pytest.raises(NvcompError, match=r"Both .* share nvidia/libnvcomp files"):
        AnsLibrary()
    load.assert_not_called()


@pytest.mark.parametrize("cuda_major", [12, 13])
@pytest.mark.parametrize("wheel_version", ["7.0.0.0", "6.0.0.0", "6.0.0.11", "6.0.0.12+local", "6.0.0"])
def test_unqualified_wheel_rejected_before_native_load(
    monkeypatch: pytest.MonkeyPatch, packages: Callable[[dict[str, str]], Mock], cuda_major: int, wheel_version: str
) -> None:
    packages({f"nvidia-libnvcomp-cu{cuda_major}": wheel_version})
    _, load = _native(monkeypatch, 6000, cuda_major * 1000)
    with pytest.raises(NvcompError, match="Unqualified nvCOMP wheel"):
        AnsLibrary()
    load.assert_not_called()


@pytest.mark.parametrize(
    "cuda_major,version,cudart",
    [(12, 7000, 12090), (13, 6100, 13040), (12, 6000, 13040), (13, 6000, 12090), (12, 6000, 0), (13, 6000, 14000)],
)
def test_native_version_and_cuda_must_match_wheel(
    monkeypatch: pytest.MonkeyPatch,
    packages: Callable[[dict[str, str]], Mock],
    cuda_major: int,
    version: int,
    cudart: int,
) -> None:
    name = f"nvidia-libnvcomp-cu{cuda_major}"
    packages({name: "6.0.0.12"})
    native, load = _native(monkeypatch, version, cudart)
    with pytest.raises(NvcompError, match=f"{name} requires nvCOMP 6000 / CUDA {cuda_major}"):
        AnsLibrary()
    load.assert_called_once()
    assert "argtypes" not in vars(native.nvcompBatchedANSCompressAsync)


@pytest.mark.parametrize("cuda_major", [12, 13])
@pytest.mark.parametrize("failure", ["library", "symbol", "workspace_symbol", "properties"])
def test_native_failures_are_not_variant_fallback_signals(
    monkeypatch: pytest.MonkeyPatch, packages: Callable[[dict[str, str]], Mock], cuda_major: int, failure: str
) -> None:
    packages({f"nvidia-libnvcomp-cu{cuda_major}": "6.0.0.12"})
    native, load = _native(monkeypatch, 6000, cuda_major * 1000)
    if failure == "library":
        load.side_effect = OSError("missing native dependency")
    elif failure == "symbol":
        del native.nvcompBatchedANSDecompressAsync
    elif failure == "workspace_symbol":
        del native.nvcompBatchedANSDecompressGetTempSize
    else:
        native.nvcompGetProperties.side_effect = None
        native.nvcompGetProperties.return_value = 10
    with pytest.raises(
        NvcompError, match="nvcompGetProperties: 10" if failure == "properties" else "Cannot bind approved"
    ):
        AnsLibrary()
    load.assert_called_once()
