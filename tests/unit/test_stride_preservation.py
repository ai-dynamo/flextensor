# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests that AllocationBlock and RawBlockController preserve tensor stride layouts.

These tests verify the fix for Fortran-contiguous (column-major) tensors created
by operations like ``weight.t()`` — used by vLLM's modelopt FP8 quantization.
Without stride preservation, packing into a block silently converts column-major
data to row-major, breaking downstream kernels that expect a specific layout.
"""

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor.allocation_block import AllocationBlock
from flextensor.collectors import TensorStatistics
from flextensor.host_pinning import HostPinner, NoOpHostPinner
from flextensor.loaders import AllocationBlockController, RawBlockController
from flextensor.utils import is_dense_layout


def _make_fortran_contiguous(rows: int, cols: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Create a Fortran-contiguous (column-major) tensor, mimicking ``weight.t()``."""
    base = torch.arange(rows * cols, dtype=dtype).reshape(cols, rows)
    return base.t()


def _tensor_metadata(tensor: torch.Tensor) -> tuple[object, ...]:
    return (
        id(tensor),
        type(tensor),
        StorageWeakRef(tensor.untyped_storage()),
        tensor.dtype,
        tensor.device,
        tensor.shape,
        tensor.stride(),
        tensor.storage_offset(),
    )


class _ScaleParameter(torch.nn.Parameter):
    """Stand in for a framework-specific Parameter subclass."""


class TestAllocationBlockStridePreservation:
    """Verify AllocationBlock preserves tensor strides through pack/copy."""

    def test_fortran_contiguous_view_has_original_strides(self):
        """Views for Fortran-contiguous tensors must keep column-major strides."""
        tensor = _make_fortran_contiguous(4, 3)
        assert not tensor.is_contiguous(), "precondition: tensor should be Fortran-contiguous, not C-contiguous"
        assert tensor.is_contiguous(memory_format=torch.contiguous_format) is False
        original_strides = tensor.stride()

        block = AllocationBlock(device="cpu", host_pinner=HostPinner())
        block.add(tensor)
        views = block.allocate()

        assert views[0].stride() == original_strides
        assert views[0].shape == tensor.shape

    def test_fortran_contiguous_data_layout_preserved_after_copy(self):
        """After copy_, the raw bytes in the block must match column-major order."""
        tensor = _make_fortran_contiguous(4, 3)
        original_data = tensor.clone()
        original_strides = tensor.stride()

        block = AllocationBlock(device="cpu", host_pinner=HostPinner())
        block.add(tensor)
        views = block.allocate()

        view = views[0]
        assert view.stride() == original_strides
        assert torch.equal(view, original_data)

        # The raw bytes in the view's storage region must match column-major
        # layout — i.e. iterating over the flat storage should give elements
        # in column-major order (col0, col1, col2, ...).
        nbytes = view.numel() * view.element_size()
        raw = torch.empty(0, dtype=torch.uint8, device="cpu")
        raw.set_(view.untyped_storage(), view.storage_offset() * view.element_size(), (nbytes,))
        flat_from_block = raw.view(view.dtype)

        raw_orig = torch.empty(0, dtype=torch.uint8, device="cpu")
        raw_orig.set_(original_data.untyped_storage(), 0, (nbytes,))
        flat_from_orig = raw_orig.view(original_data.dtype)

        assert torch.equal(flat_from_block, flat_from_orig), (
            "Raw byte order in the block must match the original column-major layout"
        )

    def test_c_contiguous_tensor_unchanged(self):
        """C-contiguous tensors should still work exactly as before."""
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        assert tensor.is_contiguous()
        original_strides = tensor.stride()

        block = AllocationBlock(device="cpu", host_pinner=HostPinner())
        block.add(tensor)
        views = block.allocate()

        assert views[0].stride() == original_strides
        assert torch.equal(views[0], tensor)

    def test_mixed_contiguous_and_fortran_tensors(self):
        """A block with both C-contiguous and Fortran-contiguous tensors."""
        c_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        f_tensor = _make_fortran_contiguous(4, 3)

        block = AllocationBlock(device="cpu", host_pinner=HostPinner())
        block.add(c_tensor)
        block.add(f_tensor)
        views = block.allocate()

        assert views[0].stride() == c_tensor.stride()
        assert views[1].stride() == f_tensor.stride()
        assert torch.equal(views[0], c_tensor)
        assert torch.equal(views[1], f_tensor)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int32])
    @pytest.mark.parametrize("shape,stride", [((), ()), ((1,), (9,)), ((0, 1), (1, 9))])
    @pytest.mark.parametrize("release", [False, True])
    def test_mixed_dtype_scalar_alignment(
        self, dtype: torch.dtype, shape: tuple[int, ...], stride: tuple[int, ...], release: bool
    ) -> None:
        """The allocation-block alternative accepts a three-byte prefix without losing layout."""
        prefix = torch.tensor([1, 2, 3], dtype=torch.uint8)
        backing = torch.full((16,), 0.5 if dtype.is_floating_point else 17, dtype=dtype)
        tensor = backing.as_strided(shape, stride, storage_offset=3)
        expected = [prefix.clone(), tensor.clone()]
        block = AllocationBlock(device="cpu", host_pinner=HostPinner(), release_tensor_memory=release)
        block.add(prefix)
        block.add(tensor)
        try:
            views = block.allocate()
            assert block.tensor_offsets == [0, 128]
            assert block.block is not None and block.block.numel() == (128 if expected[1].numel() == 0 else 256)
            for view, value in zip(views, expected, strict=True):
                assert torch.equal(view, value)
            assert views[1].dtype == dtype and views[1].shape == shape and views[1].stride() == stride
            if release:
                assert prefix.numel() == tensor.numel() == 0
        finally:
            block.release()

    def test_non_dense_strided_falls_back_to_c_contiguous(self):
        """Non-dense tensors (gaps in memory) must be packed as C-contiguous."""
        base = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        sliced = base[:, ::2]  # shape (4, 3), stride (5, 2) — has gaps
        expected_data = sliced.clone()  # clone() produces C-contiguous copy

        block = AllocationBlock(device="cpu", host_pinner=HostPinner())
        block.add(sliced)
        views = block.allocate()

        view = views[0]
        assert view.is_contiguous(), "Non-dense tensors should fall back to C-contiguous strides"
        assert view.shape == sliced.shape
        assert torch.equal(view, expected_data)


class TestRawBlockControllerStridePreservation:
    """Verify RawBlockController preserves tensor strides through combine/reconstruct."""

    def test_fortran_contiguous_roundtrip_preserves_strides(self):
        """combine + reconstruct must preserve Fortran-contiguous strides."""
        tensor = _make_fortran_contiguous(4, 3)
        original_data = tensor.clone()
        original_strides = tensor.stride()
        nbytes = tensor.numel() * tensor.element_size()

        combined = torch.zeros(nbytes, dtype=torch.uint8, device="cpu")

        controller = RawBlockController.__new__(RawBlockController)
        metadata = controller.combine_tensors([tensor], combined)
        reconstructed = controller.reconstruct_original_shapes(combined, metadata)

        result = reconstructed[0]
        assert result.stride() == original_strides, (
            f"Strides not preserved: expected {original_strides}, got {result.stride()}"
        )
        assert result.shape == original_data.shape
        assert torch.equal(result, original_data)

    def test_fortran_contiguous_raw_byte_order_preserved(self):
        """Raw bytes in the combined block must be in column-major order."""
        tensor = _make_fortran_contiguous(4, 3)
        nbytes = tensor.numel() * tensor.element_size()

        # Capture original raw byte order
        raw_orig = torch.empty(0, dtype=torch.uint8, device="cpu")
        raw_orig.set_(tensor.untyped_storage(), 0, (nbytes,))
        expected_bytes = raw_orig.clone()

        combined = torch.zeros(nbytes, dtype=torch.uint8, device="cpu")
        controller = RawBlockController.__new__(RawBlockController)
        controller.combine_tensors([tensor], combined)

        assert torch.equal(combined, expected_bytes), (
            "Raw bytes in combined block must match original column-major layout"
        )

    def test_c_contiguous_roundtrip_unchanged(self):
        """C-contiguous tensors must roundtrip without any change."""
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        original_data = tensor.clone()
        original_strides = tensor.stride()
        nbytes = tensor.numel() * tensor.element_size()

        combined = torch.zeros(nbytes, dtype=torch.uint8, device="cpu")
        controller = RawBlockController.__new__(RawBlockController)
        metadata = controller.combine_tensors([tensor], combined)
        reconstructed = controller.reconstruct_original_shapes(combined, metadata)

        result = reconstructed[0]
        assert result.stride() == original_strides
        assert torch.equal(result, original_data)

    @pytest.mark.parametrize("dtype", [torch.int32, torch.float32, torch.bfloat16, torch.uint8])
    @pytest.mark.parametrize("shape,stride", [((2, 16, 1), (16, 1, 16)), ((1,), (9,)), ((), ()), ((0, 1), (1, 9))])
    @pytest.mark.parametrize("release", [False, True])
    def test_contiguous_scalar_and_singleton_strides(
        self, dtype: torch.dtype, shape: tuple[int, ...], stride: tuple[int, ...], release: bool
    ) -> None:
        """A size-one last dimension may be contiguous without a unit final stride."""
        backing = torch.arange(64, dtype=dtype)
        tensor = backing.as_strided(shape, stride, storage_offset=3)
        assert tensor.is_contiguous()
        expected = tensor.clone()
        original_storage_bytes = backing.untyped_storage().nbytes()
        nbytes = tensor.numel() * tensor.element_size()
        expected_raw = torch.empty(0, dtype=torch.uint8)
        expected_raw.set_(tensor.untyped_storage(), 3 * tensor.element_size(), (nbytes,), (1,))
        expected_raw = expected_raw.clone()
        prefix = torch.arange(4, dtype=torch.int32)
        prefix_bytes = prefix.numel() * prefix.element_size()
        combined = torch.zeros(prefix_bytes + nbytes, dtype=torch.uint8)
        controller = RawBlockController.__new__(RawBlockController)
        controller.release_tensor_memory = release

        metadata = controller.combine_tensors([prefix, tensor], combined)
        result = controller.reconstruct_original_shapes(combined, metadata)[1]
        assert result.dtype == dtype and tuple(result.shape) == shape and result.stride() == stride
        assert torch.equal(result, expected)
        assert torch.equal(combined[prefix_bytes:], expected_raw)
        assert result.storage_offset() == prefix_bytes // tensor.element_size()
        assert backing.untyped_storage().nbytes() == original_storage_bytes
        if release:
            assert tensor.numel() == 0 and prefix.numel() == 0
        else:
            assert tensor.stride() == stride and tensor.storage_offset() == 3
            assert torch.equal(tensor, expected)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int32])
    @pytest.mark.parametrize("shape,stride", [((), ()), ((1,), (9,)), ((0, 1), (1, 9))])
    @pytest.mark.parametrize("release", [False, True])
    def test_unaligned_packing_preserves_sources_output_and_metadata(
        self, dtype: torch.dtype, shape: tuple[int, ...], stride: tuple[int, ...], release: bool
    ) -> None:
        prefix = torch.tensor([9, 1, 2, 3, 9], dtype=torch.uint8)[1:4]
        backing = torch.full((16,), 0.5 if dtype.is_floating_point else 17, dtype=dtype)
        tensor = _ScaleParameter(backing.as_strided(shape, stride, storage_offset=3), requires_grad=False)
        tensors = [prefix, tensor]
        expected = [value.detach().clone() for value in tensors]
        snapshots = [_tensor_metadata(value) for value in tensors]
        combined = torch.full((3 + tensor.numel() * tensor.element_size(),), 165, dtype=torch.uint8)
        expected_output = combined.clone()
        metadata = [(0, 1, torch.Size((1,)), torch.uint8, (1,))]
        expected_metadata = list(metadata)
        controller = RawBlockController.__new__(RawBlockController)
        controller.release_tensor_memory = release

        with pytest.raises(ValueError, match="allocation_block_transfer") as error:
            controller.combine_tensors(tensors, combined, metadata=metadata)

        assert "byte offset 3" in str(error.value) and str(dtype) in str(error.value)
        assert metadata == expected_metadata and torch.equal(combined, expected_output)
        for value, snapshot, original in zip(tensors, snapshots, expected, strict=True):
            assert _tensor_metadata(value) == snapshot
            assert torch.equal(value, original)

    @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64, torch.int32])
    @pytest.mark.parametrize("shape,stride", [((), ()), ((1,), (9,)), ((0, 1), (1, 9))])
    def test_reconstruction_rejects_unaligned_metadata(
        self, dtype: torch.dtype, shape: tuple[int, ...], stride: tuple[int, ...]
    ) -> None:
        combined = torch.arange(32, dtype=torch.uint8)
        original = combined.clone()
        storage_bytes = combined.untyped_storage().nbytes()
        tensor = torch.empty(shape, dtype=dtype)
        metadata = [(3, 3 + tensor.numel() * tensor.element_size(), torch.Size(shape), dtype, stride)]
        controller = RawBlockController.__new__(RawBlockController)
        with pytest.raises(ValueError, match="allocation_block_transfer"):
            controller.reconstruct_original_shapes(combined, metadata)
        assert torch.equal(combined, original) and combined.untyped_storage().nbytes() == storage_bytes

    @pytest.mark.parametrize("release", [False, True])
    @pytest.mark.parametrize("retain_rollback", [False, True])
    def test_invalid_later_label_preserves_sources_for_allocation_retry(
        self, release: bool, retain_rollback: bool
    ) -> None:
        tensors = {
            1: torch.nn.Parameter(torch.arange(12, dtype=torch.float32).reshape(3, 4).t(), requires_grad=False),
            2: torch.tensor([9, 1, 2, 3, 9], dtype=torch.uint8)[1:4],
            3: _ScaleParameter(torch.full((8,), 0.5)[3], requires_grad=False),
        }
        expected = {tid: value.detach().clone() for tid, value in tensors.items()}
        snapshots = {tid: _tensor_metadata(value) for tid, value in tensors.items()}
        strategy = {
            label: [
                TensorStatistics(
                    tensor_id=tid,
                    name=f"weight{tid}",
                    size_bytes=tensors[tid].numel() * tensors[tid].element_size(),
                    load_time_ms=0.0,
                )
                for tid in ids
            ]
            for label, ids in {"first": [1], "later": [2, 3]}.items()
        }
        sizes = {label: sum(stat.size_bytes for stat in stats) for label, stats in strategy.items()}
        labels = {"first": 0, "later": 0}
        controller = RawBlockController.__new__(RawBlockController)
        with pytest.raises(ValueError) as error:
            controller.__init__(
                sizes,
                {0: max(sizes.values())},
                torch.device("cpu"),
                tensors,
                strategy,
                labels,
                host_pinner=NoOpHostPinner(),
                release_tensor_memory=release,
                retain_rollback=retain_rollback,
            )
        for tid, value in tensors.items():
            assert _tensor_metadata(value) == snapshots[tid]
            assert torch.equal(value, expected[tid])
        assert not controller.block_map_cpu and not controller.block_map_gpu and not controller.block_meta_map
        assert all(
            detail in str(error.value) for detail in ("later", "weight3", "byte offset 3", "allocation_block_transfer")
        )

        # The caller explicitly chooses the padded loader after rejection. Its
        # construction rollback restores the same Parameters for a second cycle.
        for _cycle in range(2):
            alternative = AllocationBlockController(
                {0: list(labels)},
                torch.device("cpu"),
                tensors,
                strategy,
                labels,
                host_pinner=NoOpHostPinner(),
                release_tensor_memory=release,
            )
            try:
                for label in labels:
                    alternative.schedule_transfer(label, non_blocking=False)
                    for tid in alternative.label_to_cpu_tensor_id_map[label]:
                        view = alternative.tensor_id_to_view_map[tid]
                        assert torch.equal(view, expected[tid]) and view.stride() == expected[tid].stride()
            finally:
                alternative.shutdown()
            for tid, value in tensors.items():
                restored = _tensor_metadata(value)
                assert restored[:2] == snapshots[tid][:2] and restored[3:] == snapshots[tid][3:]
                assert torch.equal(value, expected[tid])

    def test_preflight_uses_deduplicated_order_and_resets_offsets_per_label(self) -> None:
        tensors = {
            1: torch.tensor([1], dtype=torch.uint8),
            2: torch.tensor([2, 3, 4], dtype=torch.uint8),
            3: torch.tensor(0.5),
            4: torch.tensor([5], dtype=torch.uint8),
            5: torch.tensor(0.25),
        }
        expected = {tid: value.clone() for tid, value in tensors.items()}
        # Packing the repeated first tensor would put weight3 at byte 5, not 4.
        # The second label must start at byte 0, not after the first label's 9 bytes.
        strategy = {
            label: [
                TensorStatistics(tensor_id=tid, name=f"weight{tid}", size_bytes=tensors[tid].nbytes, load_time_ms=0.0)
                for tid in ids
            ]
            for label, ids in {"first": [1, 2, 1, 3, 4], "second": [5]}.items()
        }
        sizes = {label: sum(stat.size_bytes for stat in stats) for label, stats in strategy.items()}
        for _cycle in range(2):
            controller = RawBlockController(
                sizes,
                {0: max(sizes.values())},
                torch.device("cpu"),
                tensors,
                strategy,
                {"first": 0, "second": 0},
                host_pinner=NoOpHostPinner(),
                retain_rollback=True,
            )
            try:
                assert controller.label_to_cpu_tensor_id_map == {"first": [1, 2, 3, 4], "second": [5]}
                assert [item[0] for item in controller.block_meta_map["first"]] == [0, 1, 4, 8]
                for label in strategy:
                    controller.schedule_transfer(label, non_blocking=False)
                    for tid, cpu_view in zip(
                        controller.label_to_cpu_tensor_id_map[label], controller.cpu_views(label), strict=True
                    ):
                        assert torch.equal(cpu_view, expected[tid])
                        assert torch.equal(controller.tensor_id_to_view_map[tid], expected[tid])
            finally:
                controller.shutdown()
            assert all(torch.equal(value, expected[tid]) for tid, value in tensors.items())

    def test_non_dense_strided_roundtrip_produces_correct_data(self):
        """Non-dense tensors are made contiguous before packing; data must survive."""
        base = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        sliced = base[:, ::2]  # shape (4, 3), stride (5, 2) — has gaps
        expected_data = sliced.clone()
        nbytes = sliced.numel() * sliced.element_size()

        combined = torch.zeros(nbytes, dtype=torch.uint8, device="cpu")
        controller = RawBlockController.__new__(RawBlockController)
        metadata = controller.combine_tensors([sliced], combined)
        reconstructed = controller.reconstruct_original_shapes(combined, metadata)

        result = reconstructed[0]
        assert result.shape == expected_data.shape
        assert torch.equal(result, expected_data)

    def test_mixed_tensors_roundtrip(self):
        """Multiple tensors with different layouts roundtrip correctly."""
        c_tensor = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        f_tensor = _make_fortran_contiguous(4, 3)
        total_bytes = (c_tensor.numel() + f_tensor.numel()) * 4

        combined = torch.zeros(total_bytes, dtype=torch.uint8, device="cpu")
        controller = RawBlockController.__new__(RawBlockController)

        c_clone = c_tensor.clone()
        f_clone = f_tensor.clone()

        metadata = controller.combine_tensors([c_tensor, f_tensor], combined)
        reconstructed = controller.reconstruct_original_shapes(combined, metadata)

        assert reconstructed[0].stride() == c_clone.stride()
        assert reconstructed[1].stride() == f_clone.stride()
        assert torch.equal(reconstructed[0], c_clone)
        assert torch.equal(reconstructed[1], f_clone)


class TestIsDenseLayout:
    """Verify is_dense_layout correctly classifies tensor memory layouts."""

    def test_c_contiguous(self):
        tensor = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        assert tensor.is_contiguous()
        assert is_dense_layout(tensor) is True

    def test_fortran_contiguous(self):
        tensor = _make_fortran_contiguous(4, 3)
        assert not tensor.is_contiguous()
        assert is_dense_layout(tensor) is True

    def test_strided_with_gaps(self):
        base = torch.arange(20, dtype=torch.float32).reshape(4, 5)
        sliced = base[:, ::2]  # shape (4, 3), stride (5, 2)
        assert is_dense_layout(sliced) is False

    def test_scalar(self):
        assert is_dense_layout(torch.tensor(1.0)) is True

    def test_1d_contiguous(self):
        assert is_dense_layout(torch.arange(10)) is True

    def test_1d_strided_with_gaps(self):
        base = torch.arange(10)
        sliced = base[::3]  # elements 0, 3, 6, 9 — stride (3,)
        assert is_dense_layout(sliced) is False

    def test_empty_tensor(self):
        assert is_dense_layout(torch.empty(0)) is True

    def test_3d_permuted_dense(self):
        tensor = torch.arange(24, dtype=torch.float32).reshape(2, 3, 4).permute(2, 0, 1)
        assert not tensor.is_contiguous()
        assert is_dense_layout(tensor) is True

    def test_3d_sliced_not_dense(self):
        base = torch.arange(60, dtype=torch.float32).reshape(3, 4, 5)
        sliced = base[:, ::2, :]  # shape (3, 2, 5), stride (20, 10, 1)
        assert is_dense_layout(sliced) is False
