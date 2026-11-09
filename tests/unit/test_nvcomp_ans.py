# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only wheel selection, ABI, fixed hints and native requirement checks."""

from __future__ import annotations

import ctypes as ct
import struct
from importlib.metadata import PackageNotFoundError, PathDistribution
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any
from unittest.mock import Mock

import pytest
from beartype import beartype
from beartype.roar import BeartypeCallHintParamViolation

from flextensor.compression import nvcomp_ans
from flextensor.compression.nvcomp_ans import Alignment, AnsLibrary, AnsRequirements, NvcompError

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


# Independent of the production constructor: nvCOMP 5.3 FP8 E4M3 / max-32, all other bytes zero.
_NATIVE_OPTIONS = struct.pack("=iiB55x", 0, 10, 32)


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


def test_native_options_have_exact_abi_and_independent_storage() -> None:
    first, second = nvcomp_ans.native_options(), nvcomp_ans.native_options()
    assert ct.sizeof(first) == 64
    assert (
        nvcomp_ans._Options.algorithm_or_backend.offset,
        nvcomp_ans._Options.data_type.offset,
        nvcomp_ans._Options.max_sub_chunk_count.offset,
        nvcomp_ans._Options.reserved.offset,
    ) == (0, 4, 8, 9)
    assert bytes(first) == bytes(second) == _NATIVE_OPTIONS
    first.algorithm_or_backend = 1
    first.data_type = 0
    first.max_sub_chunk_count = 4
    first.reserved = b"changed"
    assert bytes(second) == bytes(nvcomp_ans.native_options()) == _NATIVE_OPTIONS


@pytest.mark.parametrize("override", [{"dtype": "byte"}, {"max_sub_chunk_count": 64}])
def test_native_options_reject_overrides(override: dict[str, object]) -> None:
    with pytest.raises(TypeError, match="unexpected keyword argument"):
        nvcomp_ans.native_options(**override)


@pytest.mark.parametrize("num_chunks,chunk_bytes", [(1, 1), (3, 257), (64, 1 << 20), (1, 1 << 24), ((1 << 63) - 1, 1)])
def test_requirements_use_fixed_hints_and_exact_geometry(
    query_library: AnsLibrary, num_chunks: int, chunk_bytes: int
) -> None:
    assert query_library.requirements(num_chunks, chunk_bytes) == AnsRequirements(
        (1 << 20) + 9, 100, 200, Alignment(8, 16, 256), Alignment(16, 8, 128)
    )
    for query in (query_library._encode_alignment, query_library._decode_alignment):
        assert bytes(query.call_args.args[0]) == _NATIVE_OPTIONS
    assert query_library._max_output.call_args.args[0] == chunk_bytes
    assert bytes(query_library._max_output.call_args.args[1]) == _NATIVE_OPTIONS
    for query in (query_library._encode_temp, query_library._decode_temp):
        assert query.call_args.args[:2] == (num_chunks, chunk_bytes)
        assert bytes(query.call_args.args[2]) == _NATIVE_OPTIONS
        assert query.call_args.args[4] == num_chunks * chunk_bytes


@pytest.mark.parametrize("keyword", [False, True], ids=["positional", "keyword"])
def test_requirements_reject_options(query_library: AnsLibrary, keyword: bool) -> None:
    options = nvcomp_ans._Options()
    with pytest.raises(TypeError, match="unexpected keyword argument" if keyword else "positional"):
        if keyword:
            query_library.requirements(1, 257, options=options)
        else:
            query_library.requirements(1, 257, options)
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
        query_library.requirements(num_chunks, chunk_bytes)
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
        query_library.requirements(1, 257)


@pytest.mark.parametrize("output_bytes", [0, (1 << 25) + 1])
def test_requirements_reject_invalid_native_output_bound(query_library: AnsLibrary, output_bytes: int) -> None:
    query_library._max_output = _query_result(ct.c_size_t(output_bytes), 2)
    with pytest.raises(NvcompError, match="output bound exceeds decoder limits"):
        query_library.requirements(1, 257)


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
        query_library.requirements(1, 257)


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
        for suffix in ("GetRequiredAlignments", "GetTempSizeAsync", "Async"):
            setattr(library, f"nvcompBatchedANS{direction}{suffix}", Mock(return_value=0))
    load = Mock(return_value=library)
    monkeypatch.setattr(nvcomp_ans.ct, "CDLL", load)
    return library, load


@pytest.mark.parametrize("cuda_major,cudart", [(12, 12090), (13, 13000)])
def test_each_variant_binds_its_own_pinned_library(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    packages: Callable[[dict[str, str]], Mock],
    cuda_major: int,
    cudart: int,
) -> None:
    name = f"nvidia-libnvcomp-cu{cuda_major}"
    lookup = packages({name: "5.3.0.16"})
    native, load = _native(monkeypatch, 5300, cudart)
    library = AnsLibrary()
    assert library.package_name == name and library.package_version == "5.3.0.16"
    assert library.version == 5300 and library.cudart_version == cudart
    assert library.path == str(tmp_path / name / "nvidia/libnvcomp/lib64/libnvcomp.so.5")
    assert [call.args[0] for call in lookup.call_args_list] == ["nvidia-libnvcomp-cu12", "nvidia-libnvcomp-cu13"]
    load.assert_called_once_with(library.path)
    assert library._encode is native.nvcompBatchedANSCompressAsync
    assert library._decode is native.nvcompBatchedANSDecompressAsync
    assert library._encode.restype is ct.c_int and len(library._encode.argtypes) == 11
    assert library._decode.restype is ct.c_int and len(library._decode.argtypes) == 11


def test_no_wheel_is_actionable_and_never_searches_system_libraries(
    monkeypatch: pytest.MonkeyPatch, packages: Callable[[dict[str, str]], Mock]
) -> None:
    packages({})
    _, load = _native(monkeypatch, 5300, 13000)
    with pytest.raises(NvcompError, match=r"nvidia-libnvcomp-cu12==5\.3\.0\.16 or nvidia-libnvcomp-cu13==5\.3\.0\.16"):
        AnsLibrary()
    load.assert_not_called()


@pytest.mark.parametrize("cu13_version", ["5.3.0.16", "5.2.0.13"])
def test_coinstalled_variants_rejected_before_loading_shared_path(
    monkeypatch: pytest.MonkeyPatch, packages: Callable[[dict[str, str]], Mock], cu13_version: str
) -> None:
    packages({"nvidia-libnvcomp-cu12": "5.3.0.16", "nvidia-libnvcomp-cu13": cu13_version})
    _, load = _native(monkeypatch, 5300, 13000)
    with pytest.raises(NvcompError, match=r"Both .* share nvidia/libnvcomp files"):
        AnsLibrary()
    load.assert_not_called()


@pytest.mark.parametrize("cuda_major", [12, 13])
@pytest.mark.parametrize("wheel_version", ["5.2.0.13", "5.3.0.15", "5.3.0.16+local", "6.0.0"])
def test_unqualified_wheel_rejected_before_native_load(
    monkeypatch: pytest.MonkeyPatch, packages: Callable[[dict[str, str]], Mock], cuda_major: int, wheel_version: str
) -> None:
    packages({f"nvidia-libnvcomp-cu{cuda_major}": wheel_version})
    _, load = _native(monkeypatch, 5300, cuda_major * 1000)
    with pytest.raises(NvcompError, match="Unqualified nvCOMP wheel"):
        AnsLibrary()
    load.assert_not_called()


@pytest.mark.parametrize(
    "cuda_major,version,cudart",
    [(12, 5200, 12090), (13, 5400, 13000), (12, 5300, 13000), (13, 5300, 12090), (12, 5300, 0), (13, 5300, 14000)],
)
def test_native_version_and_cuda_must_match_wheel(
    monkeypatch: pytest.MonkeyPatch,
    packages: Callable[[dict[str, str]], Mock],
    cuda_major: int,
    version: int,
    cudart: int,
) -> None:
    name = f"nvidia-libnvcomp-cu{cuda_major}"
    packages({name: "5.3.0.16"})
    native, load = _native(monkeypatch, version, cudart)
    with pytest.raises(NvcompError, match=f"{name} requires nvCOMP 5300 / CUDA {cuda_major}"):
        AnsLibrary()
    load.assert_called_once()
    assert "argtypes" not in vars(native.nvcompBatchedANSCompressAsync)


@pytest.mark.parametrize("cuda_major", [12, 13])
@pytest.mark.parametrize("failure", ["library", "symbol", "properties"])
def test_native_failures_are_not_variant_fallback_signals(
    monkeypatch: pytest.MonkeyPatch, packages: Callable[[dict[str, str]], Mock], cuda_major: int, failure: str
) -> None:
    packages({f"nvidia-libnvcomp-cu{cuda_major}": "5.3.0.16"})
    native, load = _native(monkeypatch, 5300, cuda_major * 1000)
    if failure == "library":
        load.side_effect = OSError("missing native dependency")
    elif failure == "symbol":
        del native.nvcompBatchedANSDecompressAsync
    else:
        native.nvcompGetProperties.side_effect = None
        native.nvcompGetProperties.return_value = 10
    with pytest.raises(
        NvcompError, match="nvcompGetProperties: 10" if failure == "properties" else "Cannot bind approved"
    ):
        AnsLibrary()
    load.assert_called_once()
