# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CPU-only allocation accounting and retry-safe private payload ownership."""

from __future__ import annotations

import gc
import hashlib
import itertools
import logging
import mmap
from contextlib import nullcontext
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from flextensor import host_pinning
from flextensor.compression import binding, codec, runtime
from flextensor.compression.binding import ByteRange
from flextensor.compression.codec import AnsMetadata, Decoder, EncodedBlock, pinned_allocation_bytes
from flextensor.compression.runtime import AnsMemoryError, CpuAnsTransfer
from flextensor.core.transfer import TransferStreamSynchronizationError
from flextensor.host_pinning import HostPinner, HostPinRegistry
from flextensor.shared_gpu_blocks import SharedGpuBlocks
from flextensor.state_handler import LoaderInputData
from flextensor.strategy import NthLayerStrategy
from flextensor.tensor_manager import TensorManager

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator


@pytest.fixture
def cudart(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    fake = SimpleNamespace(cudaHostRegister=Mock(return_value=0), cudaHostUnregister=Mock(return_value=0))
    monkeypatch.setattr("flextensor.host_pinning._probe_cudart", lambda: fake)
    return fake


@pytest.fixture
def transfer(cudart: SimpleNamespace) -> Iterator[CpuAnsTransfer]:
    controller = SimpleNamespace(
        host_pinner=HostPinner(HostPinRegistry()),
        label_to_tensor_views_map={},
        block_map_cpu={},
        gpu_block_view_map={},
        get_gpu_memory_bytes=lambda: 0,
        device_gpu=torch.device("cpu"),
    )
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    yield ans
    # No real CUDA work is submitted in these tests. Remove injected failures
    # before releasing the simulated registrations in fixture cleanup.
    cudart.cudaHostUnregister.return_value = 0
    cudart.cudaHostUnregister.side_effect = None
    ans.stream = None
    ans.decoder = None
    ans.close()


@pytest.mark.parametrize("size,expected", [(0, 0), (1, 1), (64, 64), (65, 128), ((2 << 20) + 1, 4 << 20)])
def test_torch_pinned_admission_accounts_for_allocator_rounding(size: int, expected: int) -> None:
    assert pinned_allocation_bytes(size) == expected


@pytest.mark.parametrize("huge_page_bytes", [0, 2 << 20], ids=["no-thp", "thp"])
@pytest.mark.parametrize("size", [17, mmap.PAGESIZE + 17, (2 << 20) - 1, 2 << 20, (2 << 20) + 17])
def test_payload_uses_shared_allocator_and_owns_exact_view_for_two_cycles(
    transfer: CpuAnsTransfer, cudart: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, huge_page_bytes: int, size: int
) -> None:
    admit = Mock()
    mapping = Mock(wraps=host_pinning._huge_page_buffer)
    monkeypatch.setattr(runtime, "admit_host", admit)
    monkeypatch.setattr(host_pinning, "_huge_page_bytes", lambda: huge_page_bytes)
    monkeypatch.setattr(host_pinning, "_huge_page_buffer", mapping)
    allocation_bytes = runtime.aligned(size, mmap.PAGESIZE)
    for _cycle in range(2):
        with torch.device("meta"):
            payload = transfer._payload("a", size)
        assert payload.device.type == "cpu" and payload.numel() == size
        assert payload.dtype == torch.uint8 and payload.is_contiguous() and payload.storage_offset() == 0
        assert payload.untyped_storage().nbytes() == allocation_bytes
        payload.fill_(37)
        assert torch.equal(payload, torch.full_like(payload, 37))
        if huge_page_bytes and allocation_bytes >= huge_page_bytes:
            assert payload.data_ptr() % huge_page_bytes == 0
            mapping.assert_called_once_with(allocation_bytes, huge_page_bytes)
        else:
            mapping.assert_not_called()
        admit.assert_called_once_with(allocation_bytes + mmap.PAGESIZE)
        cudart.cudaHostRegister.assert_called_once_with(payload.data_ptr(), allocation_bytes, 1)
        assert transfer._payload_pinner is transfer.controller.host_pinner
        registry = transfer._payload_pinner.registry
        assert registry is not None and registry.is_registered(payload.data_ptr())
        ptr = payload.data_ptr()
        storage = StorageWeakRef(payload.untyped_storage())
        del payload
        transfer.close()
        gc.collect()
        cudart.cudaHostUnregister.assert_called_once_with(ptr)
        assert storage.expired() and not registry and not transfer._private_payloads
        for mock in (admit, mapping, cudart.cudaHostRegister, cudart.cudaHostUnregister):
            mock.reset_mock()


def test_payload_admission_precedes_allocation(transfer: CpuAnsTransfer, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runtime, "admit_host", Mock(side_effect=AnsMemoryError("injected host admission")))
    allocate = Mock(side_effect=AssertionError("allocated before admission"))
    monkeypatch.setattr(transfer._payload_pinner, "allocate", allocate)
    with pytest.raises(AnsMemoryError, match="injected host admission"):
        transfer._payload("a", 17)
    allocate.assert_not_called()
    assert not transfer._private_payloads and not transfer._payload_pinner.registry


def test_payload_allocation_failure_does_not_invent_an_owner(
    transfer: CpuAnsTransfer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(transfer._payload_pinner, "allocate", Mock(side_effect=MemoryError("injected allocation")))
    with pytest.raises(MemoryError, match="injected allocation"):
        transfer._payload("a", 17)
    assert not transfer._private_payloads and not transfer._payload_pinner.registry
    transfer.close()


@pytest.mark.parametrize("retry_unregister", [False, True])
def test_payload_post_registration_failure_keeps_owner_for_retry(
    transfer: CpuAnsTransfer, cudart: SimpleNamespace, monkeypatch: pytest.MonkeyPatch, retry_unregister: bool
) -> None:
    monkeypatch.setattr(host_pinning, "_huge_page_bytes", lambda: 2 << 20)

    def fail_check(_block: torch.Tensor, _huge_page_bytes: int) -> None:
        raise RuntimeError("injected backing inspection failure")

    monkeypatch.setattr(host_pinning, "_check_huge_page_backing", fail_check)
    for _cycle in range(2):
        with pytest.raises(RuntimeError, match="injected backing inspection failure") as caught:
            transfer._payload("a", (2 << 20) + 17)
        payload = transfer._private_payloads["a"]
        assert caught.value.__dict__["_host_allocation_owner"] is payload
        ptr = payload.untyped_storage().data_ptr()
        storage = StorageWeakRef(payload.untyped_storage())
        assert transfer._payload_pinner.registry.is_registered(ptr)
        del caught, payload
        if retry_unregister:
            cudart.cudaHostUnregister.return_value = 1
            with pytest.raises(RuntimeError, match="retry cleanup"):
                transfer.close()
            assert "a" in transfer._private_payloads and not storage.expired()
            assert transfer._payload_pinner.registry.is_registered(ptr)
        cudart.cudaHostUnregister.return_value = 0
        transfer.close()
        gc.collect()
        assert storage.expired() and not transfer._private_payloads and not transfer._payload_pinner.registry
        assert cudart.cudaHostUnregister.call_count == (2 if retry_unregister else 1)
        cudart.cudaHostUnregister.reset_mock()


def test_payload_reuses_manual_registry_but_does_not_release_unrelated_pins(
    transfer: CpuAnsTransfer, cudart: SimpleNamespace
) -> None:
    registry = transfer.controller.host_pinner.registry
    assert registry is not None
    unrelated = torch.empty(32, dtype=torch.uint8, device="cpu")
    registry.pin_in_place(unrelated)
    payload = transfer._payload("a", mmap.PAGESIZE + 1)
    assert transfer._payload_pinner is transfer.controller.host_pinner
    transfer.close()
    cudart.cudaHostUnregister.assert_called_once_with(payload.data_ptr())
    assert registry.is_registered(unrelated.data_ptr())
    assert registry.release(unrelated.data_ptr())


@pytest.mark.parametrize("follower", [False, True])
def test_transfer_rejects_torch_pinner_before_allocation(follower: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    controller = SimpleNamespace(host_pinner=HostPinner(), label_to_tensor_views_map={})
    allocation = Mock()
    monkeypatch.setattr(runtime.mmap, "mmap", allocation)
    monkeypatch.setattr(torch, "empty", allocation)
    with pytest.raises(ValueError, match="pinned_memory_mode='host_register'"):
        CpuAnsTransfer(controller, 2 << 20, None, follower=follower)
    allocation.assert_not_called()


def test_duplicate_private_allocation_is_rejected(transfer: CpuAnsTransfer, cudart: SimpleNamespace) -> None:
    payload = transfer._payload("a", 17)
    with pytest.raises(RuntimeError, match="already owns"):
        transfer._payload("a", 17)
    assert transfer._private_payloads["a"] is payload
    assert cudart.cudaHostRegister.call_count == 1


def test_partial_pin_failure_remains_owned_for_cleanup(transfer: CpuAnsTransfer, cudart: SimpleNamespace) -> None:
    cudart.cudaHostRegister.return_value = 1
    with pytest.raises(RuntimeError, match="cudaHostRegister failed"):
        transfer._payload("a", 17)
    assert "a" in transfer._private_payloads
    transfer.close()
    assert not transfer._private_payloads
    cudart.cudaHostUnregister.assert_not_called()


def test_registration_becoming_unavailable_never_uses_torch_fallback(
    transfer: CpuAnsTransfer, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("flextensor.host_pinning._probe_cudart", lambda: None)
    monkeypatch.setattr(
        "flextensor.host_pinning._host_register_unavailability_reason", lambda: ("injected unavailable", None)
    )
    torch_pin = Mock()
    monkeypatch.setattr(torch.Tensor, "pin_memory", torch_pin)
    with pytest.raises(RuntimeError, match="injected unavailable"):
        transfer._payload("a", 17)
    torch_pin.assert_not_called()
    assert "a" in transfer._private_payloads
    transfer.close()
    assert not transfer._private_payloads


def test_failed_sync_never_unregisters_payload(transfer: CpuAnsTransfer, cudart: SimpleNamespace) -> None:
    payload = transfer._payload("a", 17)
    stream = Mock(spec=torch.cuda.Stream)
    stream.synchronize.side_effect = RuntimeError("injected sync failure")
    transfer.stream = stream
    with pytest.raises(TransferStreamSynchronizationError, match="injected sync"):
        transfer.close()
    cudart.cudaHostUnregister.assert_not_called()
    assert transfer._private_payloads["a"] is payload
    assert transfer._payload_pinner.registry.is_registered(payload.data_ptr())
    stream.synchronize.side_effect = None
    transfer.close()
    cudart.cudaHostUnregister.assert_called_once_with(payload.data_ptr())


def test_failed_decoder_close_never_unregisters_payload(transfer: CpuAnsTransfer, cudart: SimpleNamespace) -> None:
    transfer._payload("a", 17)
    decoder = Mock(spec=Decoder)
    decoder.close.side_effect = TransferStreamSynchronizationError("injected decoder sync failure")
    transfer.decoder = decoder
    with pytest.raises(TransferStreamSynchronizationError):
        transfer.close()
    assert transfer.decoder is decoder and transfer._private_payloads
    cudart.cudaHostUnregister.assert_not_called()
    decoder.close.side_effect = None
    transfer.close()
    assert not transfer._private_payloads and transfer.decoder is None


def test_failed_unregister_keeps_owner_for_retry(transfer: CpuAnsTransfer, cudart: SimpleNamespace) -> None:
    payload = transfer._payload("a", 17)
    ptr = payload.data_ptr()
    cudart.cudaHostUnregister.return_value = 1
    with pytest.raises(RuntimeError, match="retry cleanup"):
        transfer.close()
    assert transfer._private_payloads["a"] is payload
    assert transfer._payload_pinner.registry.is_registered(ptr)
    cudart.cudaHostUnregister.return_value = 0
    transfer.close()
    assert not transfer._private_payloads and not transfer._payload_pinner.registry
    assert cudart.cudaHostUnregister.call_count == 2


@pytest.mark.parametrize("memory_rejection", [False, True])
@pytest.mark.parametrize("sync_failure", [False, True])
def test_calibration_reject_releases_only_after_successful_sync(
    transfer: CpuAnsTransfer,
    cudart: SimpleNamespace,
    monkeypatch: pytest.MonkeyPatch,
    memory_rejection: bool,
    sync_failure: bool,
) -> None:
    transfer.layouts["a"] = ()
    stream = Mock(spec=torch.cuda.Stream)
    transfer.stream = stream

    def reject(label: str) -> None:
        transfer._payload(label, 17)
        if memory_rejection:
            raise AnsMemoryError("injected admission rejection")

    monkeypatch.setattr(transfer, "_candidate", reject)
    if sync_failure:
        stream.synchronize.side_effect = RuntimeError("injected sync failure")
        with pytest.raises(TransferStreamSynchronizationError):
            transfer._calibrate()
        assert transfer._private_payloads
        cudart.cudaHostUnregister.assert_not_called()
    else:
        transfer._calibrate()
        assert not transfer._private_payloads and not transfer.blocks
        cudart.cudaHostUnregister.assert_called_once()
    assert transfer._rejections == ({"memory": 1} if memory_rejection else {})


def test_combined_admission_releases_dropped_payload(transfer: CpuAnsTransfer, monkeypatch: pytest.MonkeyPatch) -> None:
    metadata = AnsMetadata(32, 17, (ByteRange(0, 17),), 1)
    for label in ("a", "b"):
        transfer.blocks[label] = EncodedBlock(transfer._payload(label, 17), metadata)
    monkeypatch.setattr(transfer, "_bind_selected", Mock(side_effect=[AnsMemoryError("combined admission"), None]))
    transfer._admit_selected()
    assert set(transfer.blocks) == set(transfer._private_payloads) == {"a"}
    assert transfer._rejections == {"memory": 1}
    assert len(transfer._payload_pinner.registry) == 1


class _BudgetController:
    """CPU storage and simulated CUDA accounting for a deferred eight-MiB output slot."""

    ans_transfer: CpuAnsTransfer

    def __init__(self) -> None:
        self.host_pinner = HostPinner(HostPinRegistry())
        self.device_gpu = torch.device("cpu")
        self.block_map_cpu = {
            label: torch.full((32,), value, dtype=torch.uint8) for value, label in enumerate(("a", "b"))
        }
        self.label_to_tensor_views_map: dict[str, list[torch.Tensor]] = {}
        self.gpu_block_view_map: dict[str, torch.Tensor] = {}
        self.slot: torch.Tensor | None = None
        self.codec_bytes = 0
        self.available_bytes = 1 << 30

    def allocate(self) -> None:
        self.slot = torch.empty(8 << 20, dtype=torch.uint8)
        for index, label in enumerate(self.block_map_cpu):
            output = self.slot[index * 32 : (index + 1) * 32]
            self.gpu_block_view_map[label] = output
            self.label_to_tensor_views_map[label] = [output[4:28].view(torch.float32).view(2, 3)]

    def get_gpu_memory_bytes(self) -> int:
        return (self.slot.numel() if self.slot is not None else 0) + self.codec_bytes

    def get_tensor_id_to_view_mapping(self) -> dict[int, torch.Tensor]:
        return {}


def _use_timings(monkeypatch: pytest.MonkeyPatch, samples: Iterator[float]) -> None:
    def measure(operation: Callable[[], None], _stream: torch.cuda.Stream) -> float:
        operation()
        return next(samples)

    monkeypatch.setattr(runtime, "measure", measure)


@pytest.fixture
def budget_controller(cudart: SimpleNamespace, monkeypatch: pytest.MonkeyPatch) -> _BudgetController:
    """Simulate only CUDA/codec operations; keep preparation, selection and admission real."""
    controller = _BudgetController()
    monkeypatch.setattr(runtime, "AnsLibrary", object)
    monkeypatch.setattr(runtime, "validate_capacity", Mock())
    monkeypatch.setattr(runtime, "_trim_pinned_cache", Mock())
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_: controller.get_gpu_memory_bytes())
    monkeypatch.setattr(torch.cuda, "device", lambda *_: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(
        runtime.CUDAMemorySnapshot,
        "capture",
        lambda _: SimpleNamespace(
            allocated_bytes=controller.get_gpu_memory_bytes(), available_bytes=controller.available_bytes
        ),
    )

    def encode(
        source: torch.Tensor,
        _library: object,
        _stream: torch.cuda.Stream,
        _capacity: int,
        admit_gpu: Callable[[int], None],
        _admit_host: Callable[[int], None],
        *,
        allocate_payload: Callable[[int], torch.Tensor],
    ) -> EncodedBlock:
        # A constant block encodes to one byte. Candidate b costs one byte more
        # than a, crossing the eight-MiB admission boundary (including slack).
        admit_gpu((6 << 20) + int(source[0]))
        payload = allocate_payload(1)
        payload.copy_(source[:1])
        return EncodedBlock(payload, AnsMetadata(source.numel(), 1, (ByteRange(0, 1),), 1))

    class ConstantDecoder:
        def __init__(
            self,
            _library: object,
            _stream: torch.cuda.Stream,
            targets: dict[str, tuple[EncodedBlock, torch.Tensor]],
            _capacity: int,
            admit_gpu: Callable[[int], None],
        ) -> None:
            admit_gpu(6 << 20)
            self.targets = targets
            self.groups = dict.fromkeys(targets, (None,))
            self.gpu_bytes = 6 << 20
            controller.codec_bytes += self.gpu_bytes

        def enqueue(self, label: str) -> None:
            block, output = self.targets[label]
            output.copy_(block.payload.expand_as(output))

        def restore(self, label: str, admit_host: Callable[[int], None]) -> torch.Tensor:
            self.enqueue(label)
            output = self.targets[label][1]
            admit_host(output.numel())
            return output.clone()

        def check(self) -> None:
            pass

        def close(self) -> None:
            controller.codec_bytes -= self.gpu_bytes
            self.gpu_bytes = 0

    monkeypatch.setattr(runtime, "encode_block", encode)
    monkeypatch.setattr(runtime, "Decoder", ConstantDecoder)
    _use_timings(monkeypatch, itertools.cycle([2.0, 1.0]))
    return controller


def _ready_messages(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [message for message in caplog.messages if message.startswith("CPU-ANS ready ")]


def _zero_selection_warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    records = [record for record in caplog.records if record.getMessage().startswith("CPU-ANS selected no compressed")]
    assert all(record.levelno == logging.WARNING for record in records)
    return [record.getMessage() for record in records]


def _zero_selection_warning(total: int, rejections: dict[str, int]) -> str:
    return (
        f"CPU-ANS selected no compressed blocks device=cuda:0 compressed_blocks=0/{total} "
        f"not-smaller={rejections.get('not-smaller', 0)} not-faster={rejections.get('not-faster', 0)} "
        f"invalid-timing={rejections.get('invalid-timing', 0)} memory={rejections.get('memory', 0)} "
        f"plan={rejections.get('plan', 0)}; "
        "continuing raw offloading. Set cpu_ans_enabled=False or FT_CPU_ANS_ENABLED=false to skip calibration "
        "on future loader builds. Enable INFO logging for flextensor.compression for per-block details."
    )


@pytest.mark.parametrize("shared_ready", [None, False, True], ids=["missing", "unready", "ready"])
@pytest.mark.parametrize("deferred", [False, True], ids=["allocated", "deferred"])
@pytest.mark.parametrize("budgeted", [False, True], ids=["unlimited", "budgeted"])
@pytest.mark.parametrize("retry", [False, True], ids=["success", "retry"])
def test_prepare_slot_readiness_and_budget_outcomes(
    budget_controller: _BudgetController,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    shared_ready: bool | None,
    deferred: bool,
    budgeted: bool,
    retry: bool,
) -> None:
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    controller = budget_controller
    if shared_ready is not None:
        monkeypatch.setattr(controller, "shared_ready", shared_ready, raising=False)
    if not deferred:
        controller.allocate()
    headroom = (16 << 20) - controller.get_gpu_memory_bytes() if budgeted else None
    manager = TensorManager.__new__(TensorManager)
    manager.cpu_ans_enabled = True
    manager.ans_buffer_bytes = 2 << 20
    manager.ans_memory_accounting = budgeted
    manager._ans_memory_accounting_warned = False
    manager.model = None
    manager.tensors_map = {}
    manager._max_gpu_mem_fraction = None
    manager.load_from_shm = False
    manager.device_gpu = torch.device("cuda:0")
    manager._configure_cpu_ans(controller, LoaderInputData(gpu_budget_bytes=16 << 20))
    ans = controller.ans_transfer
    assert ans.gpu_headroom == headroom
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    sources = dict(controller.block_map_cpu)
    expected = {label: raw.clone() for label, raw in sources.items()}
    try:
        # The explicit flag wins even if a controller advertises shared_ready=True.
        ans.prepare(stream, slots_ready=False)
        assert ans.stream is stream and not ans.prepared and ans.gpu_headroom == headroom
        assert ans.library is None and ans.decoder is None and not ans.blocks and not ans._private_payloads
        assert not _ready_messages(caplog) and not _zero_selection_warnings(caplog)
        assert set(controller.block_map_cpu) == {"a", "b"}
        assert all(torch.equal(raw, expected[label]) for label, raw in controller.block_map_cpu.items())
        if deferred:
            assert not ans.layouts
            controller.allocate()
        if retry:
            monkeypatch.setattr(
                runtime, "AnsLibrary", Mock(side_effect=[RuntimeError("injected init failure"), object()])
            )
            with pytest.raises(RuntimeError, match="injected init failure"):
                ans.prepare(stream, slots_ready=True)
            assert not ans.prepared and not ans.blocks and controller.codec_bytes == 0
            assert not _ready_messages(caplog) and not _zero_selection_warnings(caplog)
            assert ans.gpu_headroom == (8 << 20 if budgeted else None)
            assert set(controller.block_map_cpu) == {"a", "b"}
            assert all(torch.equal(raw, expected[label]) for label, raw in controller.block_map_cpu.items())

        ans.prepare(stream, slots_ready=True)
        selected = {"a"} if budgeted else {"a", "b"}
        assert ans.prepared
        assert set(ans.blocks) == set(ans._private_payloads) == selected
        assert set(controller.block_map_cpu) == {"a", "b"} - selected
        assert ans.gpu_headroom == (8 << 20 if budgeted else None)
        assert controller.codec_bytes == ans.gpu_bytes == 6 << 20
        for label in expected:
            assert ans.layouts[label] == (runtime.TensorLayout(4, torch.float32, (2, 3), (3, 1)),)
            assert torch.equal(ans.cpu_views(label)[0], expected[label][4:28].view(torch.float32).view(2, 3))
            if label not in selected:
                assert controller.block_map_cpu[label] is sources[label]
                assert torch.equal(controller.block_map_cpu[label], expected[label])

        # Six MiB of live codec plus two MiB safety slack fits exactly; one
        # additional byte must fail only when the explicit budget is enabled.
        ans._admit_gpu(0)
        if budgeted:
            with pytest.raises(AnsMemoryError):
                ans._admit_gpu(1)
        else:
            ans._admit_gpu(1)
        decoder = ans.decoder
        ans.prepare(stream, slots_ready=True)
        ans.prepare(Mock(spec=torch.cuda.Stream), slots_ready=False)
        assert ans.decoder is decoder and ans.stream is stream
        assert ans.gpu_headroom == (8 << 20 if budgeted else None) and set(ans.blocks) == selected
        # Count the full 32-byte packed blocks, not just their 24-byte tensor views.
        assert _ready_messages(caplog) == [
            f"CPU-ANS ready device=cuda:0 compressed_blocks={len(selected)}/2 "
            f"raw_bytes={32 * len(selected)} compressed_bytes={len(selected)} codec_gpu_bytes={6 << 20}"
        ]
        assert not _zero_selection_warnings(caplog)
        assert ans._rejections == ({"memory": 1} if budgeted else {})
        controller.available_bytes = (2 << 20) - 1
        with pytest.raises(AnsMemoryError):
            ans._admit_gpu(0)
    finally:
        ans.close()
    assert controller.codec_bytes == 0 and not ans.blocks and not ans._private_payloads
    assert not controller.host_pinner.registry


@pytest.mark.parametrize("accounting", [False, True])
def test_accounting_two_cycles_preserve_selection_and_reporting(
    budget_controller: _BudgetController,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    accounting: bool,
) -> None:
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    controller = budget_controller
    monkeypatch.setattr("flextensor.tensor_manager.make_host_pinner", lambda *_: controller.host_pinner)
    monkeypatch.setattr(torch.cuda, "Event", Mock())
    manager = TensorManager(
        "cuda:0",
        NthLayerStrategy(1),
        pinned_memory_mode="host_register",
        cpu_ans_enabled=True,
        ans_buffer_bytes=2 << 20,
        ans_memory_accounting=accounting,
    )
    controller.allocate()
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    expected = {label: raw.clone() for label, raw in controller.block_map_cpu.items()}
    try:
        for cycle in range(2):
            controller.block_map_cpu = {label: raw.clone() for label, raw in expected.items()}
            manager._configure_cpu_ans(controller, LoaderInputData(gpu_budget_bytes=16 << 20))
            ans = controller.ans_transfer
            try:
                ans.prepare(stream, slots_ready=True)
                assert set(ans.blocks) == ({"a"} if accounting else {"a", "b"})
                assert ans.gpu_bytes == controller.codec_bytes == 6 << 20
                count = 1 if accounting else 2
                assert _ready_messages(caplog) == [
                    f"CPU-ANS ready device=cuda:0 compressed_blocks={count}/2 "
                    f"raw_bytes={32 * count} compressed_bytes={count} codec_gpu_bytes={6 << 20}"
                ] * (cycle + 1)
                assert not _zero_selection_warnings(caplog)
                assert ans._rejections == ({"memory": 1} if accounting else {})
                for label, raw in expected.items():
                    torch.testing.assert_close(
                        ans.cpu_views(label)[0], raw[4:28].view(torch.float32).view(2, 3), rtol=0, atol=0
                    )
            finally:
                ans.close()
            assert controller.codec_bytes == 0 and not controller.host_pinner.registry
    finally:
        manager.shutdown()


@pytest.mark.parametrize("selected", [set(), {"a"}], ids=["all-raw", "mixed"])
def test_ready_bytes_exclude_candidates_dropped_by_combined_admission(
    budget_controller: _BudgetController,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    selected: set[str],
) -> None:
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    controller = budget_controller
    controller.allocate()
    expected = {label: raw.clone() for label, raw in controller.block_map_cpu.items()}
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    bind_selected = ans._bind_selected

    def bind() -> None:
        if len(ans.blocks) > len(selected):
            raise AnsMemoryError("injected combined admission rejection")
        bind_selected()

    monkeypatch.setattr(ans, "_bind_selected", bind)
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    try:
        ans.prepare(stream, slots_ready=True)
        assert ans.prepared and set(ans.blocks) == set(ans._private_payloads) == selected
        assert set(controller.block_map_cpu) == {"a", "b"} - selected
        assert len(controller.host_pinner.registry) == len(selected)
        gpu_bytes = 6 << 20 if selected else 0
        assert ans.gpu_bytes == controller.codec_bytes == gpu_bytes
        assert (ans.decoder is None) == (not selected)
        rejections = {"memory": 2 - len(selected)}
        assert ans._rejections == rejections
        assert _zero_selection_warnings(caplog) == ([] if selected else [_zero_selection_warning(2, rejections)])
        assert _ready_messages(caplog) == [
            f"CPU-ANS ready device=cuda:0 compressed_blocks={len(selected)}/2 "
            f"raw_bytes={32 * len(selected)} compressed_bytes={len(selected)} codec_gpu_bytes={gpu_bytes}"
        ]
        for label, raw in expected.items():
            torch.testing.assert_close(
                ans.cpu_views(label)[0], raw[4:28].view(torch.float32).view(2, 3), rtol=0, atol=0
            )
    finally:
        ans.close()
    assert controller.codec_bytes == 0 and not controller.host_pinner.registry


@pytest.mark.parametrize("selected", [set(), {"a"}], ids=["all-raw", "mixed"])
def test_ready_bytes_use_attached_follower_metadata(
    budget_controller: _BudgetController,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    selected: set[str],
) -> None:
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    controller = budget_controller
    controller.allocate()
    expected = {label: raw.clone() for label, raw in controller.block_map_cpu.items()}
    payload = expected["a"][:1].clone()
    descriptors = {
        "a": {
            "metadata": AnsMetadata(32, 1, (ByteRange(0, 1),), 1).to_dict(),
            "buffer_bytes": 2 << 20,
            "sha256": hashlib.sha256(payload.numpy()).hexdigest(),
        }
    }
    monkeypatch.setattr(controller, "use_shm", True, raising=False)
    ans = CpuAnsTransfer(controller, 2 << 20, None, follower=True, descriptors=descriptors if selected else {})
    monkeypatch.setattr(ans, "_segment", Mock(return_value=payload))
    monkeypatch.setattr(runtime, "encode_block", Mock(side_effect=AssertionError("Followers must not calibrate")))
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    try:
        ans.prepare(stream, slots_ready=True)
        assert ans.prepared and set(ans.blocks) == selected and not ans._private_payloads
        assert set(controller.block_map_cpu) == {"a", "b"} - selected
        if selected:
            assert ans.blocks["a"].payload is payload
        gpu_bytes = 6 << 20 if selected else 0
        assert ans.gpu_bytes == controller.codec_bytes == gpu_bytes
        assert not ans._rejections and not _zero_selection_warnings(caplog)
        assert _ready_messages(caplog) == [
            f"CPU-ANS ready device=cuda:0 compressed_blocks={len(selected)}/2 raw_bytes={32 * len(selected)} "
            f"compressed_bytes={len(selected)} codec_gpu_bytes={gpu_bytes}"
        ]
        for label, raw in expected.items():
            torch.testing.assert_close(
                ans.cpu_views(label)[0], raw[4:28].view(torch.float32).view(2, 3), rtol=0, atol=0
            )
    finally:
        ans.close()
    assert controller.codec_bytes == 0 and not controller.host_pinner.registry


@pytest.mark.parametrize(
    "outcome", ["not-smaller", "not-faster", "invalid-timing", "gpu-memory", "host-memory", "combined-memory"]
)
def test_zero_selection_warns_once_per_successful_loader(
    budget_controller: _BudgetController,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    outcome: str,
) -> None:
    caplog.set_level(logging.WARNING, logger=runtime.__name__)
    controller = budget_controller
    sources = dict(controller.block_map_cpu)
    expected = {label: raw.clone() for label, raw in sources.items()}
    rejections = {"memory" if outcome.endswith("memory") else outcome: 2}
    if outcome == "not-smaller":
        monkeypatch.setattr(runtime, "encode_block", Mock(return_value=None))
    elif outcome in {"not-faster", "invalid-timing"}:
        _use_timings(monkeypatch, itertools.cycle([2.0, 2.0 if outcome == "not-faster" else float("nan")]))
    elif outcome == "host-memory":
        monkeypatch.setattr(runtime, "admit_host", Mock(side_effect=AnsMemoryError("injected host admission")))
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    for cycle in range(2):
        for raw in sources.values():
            controller.host_pinner.pin(raw)
        ans = CpuAnsTransfer(controller, 2 << 20, 0 if outcome == "gpu-memory" else None)
        if outcome == "combined-memory":
            monkeypatch.setattr(ans, "_bind_selected", Mock(side_effect=AnsMemoryError("injected combined admission")))
        try:
            ans.prepare(stream, slots_ready=False)
            assert not ans.prepared and ans.library is None
            assert _zero_selection_warnings(caplog) == [_zero_selection_warning(2, rejections)] * cycle
            if controller.slot is None:
                assert not ans.layouts
                controller.allocate()
            ans.prepare(stream, slots_ready=True)
            ans.prepare(stream, slots_ready=True)
            ans.prepare(Mock(spec=torch.cuda.Stream), slots_ready=False)
            assert ans.prepared and ans.stream is stream
            assert not ans.blocks and not ans._private_payloads and ans.decoder is None
            assert ans.gpu_bytes == controller.codec_bytes == 0
            assert _zero_selection_warnings(caplog) == [_zero_selection_warning(2, rejections)] * (cycle + 1)
            assert ans._rejections == rejections
            assert not _ready_messages(caplog)  # The warning remains visible with INFO disabled.
            assert set(controller.block_map_cpu) == set(sources)
            assert set(controller.host_pinner.registry._entries) == {raw.data_ptr() for raw in sources.values()}
            for label, raw in sources.items():
                assert controller.block_map_cpu[label] is raw and torch.equal(raw, expected[label])
                assert not ans.enqueue(label)
                torch.testing.assert_close(
                    ans.cpu_views(label)[0], expected[label][4:28].view(torch.float32).view(2, 3), rtol=0, atol=0
                )
        finally:
            ans.close()
        assert not controller.host_pinner.registry and controller.codec_bytes == 0


def test_zero_selection_counts_terminal_rejections_once(
    budget_controller: _BudgetController, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    controller = budget_controller
    labels = ["size", "speed", "invalid", "candidate-memory", "combined-a", "combined-b"]
    controller.block_map_cpu = {
        label: torch.full((32,), index, dtype=torch.uint8) for index, label in enumerate(labels)
    }
    controller.allocate()
    expected = {label: raw.clone() for label, raw in controller.block_map_cpu.items()}
    encode_block = runtime.encode_block
    evaluated = []

    def encode(
        source: torch.Tensor,
        library: object,
        stream: torch.cuda.Stream,
        capacity: int,
        admit_gpu: Callable[[int], None],
        admit_host: Callable[[int], None],
        *,
        allocate_payload: Callable[[int], torch.Tensor],
    ) -> EncodedBlock | None:
        label = labels[int(source[0])]
        evaluated.append(label)
        if label == "size":
            return None
        if label == "candidate-memory":
            raise AnsMemoryError("injected candidate admission")
        return encode_block(source, library, stream, capacity, admit_gpu, admit_host, allocate_payload=allocate_payload)

    monkeypatch.setattr(runtime, "encode_block", encode)
    _use_timings(monkeypatch, iter([2.0, 2.0, 2.0, float("nan"), 2.0, 1.0, 2.0, 1.0]))
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    monkeypatch.setattr(ans, "_bind_selected", Mock(side_effect=AnsMemoryError("injected combined admission")))
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    try:
        ans.prepare(stream, slots_ready=True)
        rejections = {"not-smaller": 1, "not-faster": 1, "invalid-timing": 1, "memory": 3}
        assert evaluated == labels and ans._rejections == rejections
        assert sum(ans._rejections.values()) == len(labels)
        assert not ans.blocks and not ans._private_payloads and not controller.host_pinner.registry
        assert ans.gpu_bytes == controller.codec_bytes == 0
        assert _zero_selection_warnings(caplog) == [_zero_selection_warning(6, rejections)]
        assert set(controller.block_map_cpu) == set(expected)
        for label, raw in expected.items():
            assert torch.equal(ans._raw(label), raw)
    finally:
        ans.close()
    assert not controller.host_pinner.registry and controller.codec_bytes == 0


def test_zero_selection_retry_discards_failed_attempt_counts(
    budget_controller: _BudgetController, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    controller = budget_controller
    controller.allocate()
    sources = dict(controller.block_map_cpu)
    expected = {label: raw.clone() for label, raw in sources.items()}
    for raw in sources.values():
        controller.host_pinner.pin(raw)
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    try:
        with monkeypatch.context() as failed:
            failed.setattr(runtime, "encode_block", Mock(side_effect=[None, RuntimeError("injected encode failure")]))
            with pytest.raises(RuntimeError, match="injected encode failure"):
                ans.prepare(stream, slots_ready=True)
        assert not ans.prepared and not ans.blocks and not ans._private_payloads
        assert ans._rejections == {"not-smaller": 1}
        assert not _ready_messages(caplog) and not _zero_selection_warnings(caplog)
        assert controller.codec_bytes == 0
        for label, raw in sources.items():
            assert controller.block_map_cpu[label] is raw and torch.equal(raw, expected[label])
            assert controller.host_pinner.registry.is_registered(raw.data_ptr())
        _use_timings(monkeypatch, itertools.cycle([2.0, 2.0]))
        ans.prepare(stream, slots_ready=True)
        ans.prepare(stream, slots_ready=True)
        assert ans.prepared and not ans.blocks and not ans._private_payloads and ans.decoder is None
        assert ans._rejections == {"not-faster": 2}
        assert _zero_selection_warnings(caplog) == [_zero_selection_warning(2, {"not-faster": 2})]
        assert _ready_messages(caplog) == [
            "CPU-ANS ready device=cuda:0 compressed_blocks=0/2 raw_bytes=0 compressed_bytes=0 codec_gpu_bytes=0"
        ]
        for label, raw in sources.items():
            assert controller.block_map_cpu[label] is raw and torch.equal(raw, expected[label])
            assert controller.host_pinner.registry.is_registered(raw.data_ptr())
    finally:
        ans.close()
    assert not controller.host_pinner.registry and controller.codec_bytes == 0


@pytest.mark.parametrize("compressed", [False, True], ids=["all-raw", "winners"])
def test_failed_pool_claim_cleanup_has_no_success_summary(
    budget_controller: _BudgetController,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    compressed: bool,
) -> None:
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    controller = budget_controller
    controller.allocate()
    expected = {label: raw.clone() for label, raw in controller.block_map_cpu.items()}
    pool = SharedGpuBlocks("cpu")
    pool._storage = controller.slot
    monkeypatch.setattr(controller, "shared_gpu_blocks", pool, raising=False)
    if not compressed:
        monkeypatch.setattr(runtime, "encode_block", Mock(return_value=None))
    ans = CpuAnsTransfer(controller, 2 << 20, None)
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")

    def fail_claim_sync() -> None:
        stream.synchronize.side_effect = RuntimeError("injected output claim sync failure")

    monkeypatch.setattr(runtime, "_trim_pinned_cache", fail_claim_sync)
    try:
        with pytest.raises(TransferStreamSynchronizationError, match="injected output claim sync failure"):
            ans.prepare(stream, slots_ready=True)
        assert not ans.prepared and not _ready_messages(caplog) and not _zero_selection_warnings(caplog)
        assert pool._forward_owner is pool._owner is ans
        selected = {"a", "b"} if compressed else set()
        assert set(ans.blocks) == set(ans._private_payloads) == selected
        assert set(controller.block_map_cpu) == {"a", "b"} - selected
        assert ans.gpu_bytes == controller.codec_bytes == (6 << 20 if compressed else 0)
        stream.synchronize.side_effect = None
        for label, raw in expected.items():
            torch.testing.assert_close(
                ans.cpu_views(label)[0], raw[4:28].view(torch.float32).view(2, 3), rtol=0, atol=0
            )
    finally:
        stream.synchronize.side_effect = None
        ans.close()
    assert pool._owner is pool._forward_owner is None and pool._lease_depth == 0
    assert not controller.host_pinner.registry


@pytest.mark.parametrize("follower", [False, True])
def test_empty_plan_is_not_a_rejected_calibration(
    budget_controller: _BudgetController,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    follower: bool,
) -> None:
    caplog.set_level(logging.INFO, logger=runtime.__name__)
    controller = budget_controller
    controller.block_map_cpu.clear()
    controller.allocate()
    monkeypatch.setattr(runtime, "encode_block", Mock(side_effect=AssertionError("Empty plan was calibrated")))
    ans = CpuAnsTransfer(controller, 2 << 20, None, follower=follower)
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    try:
        ans.prepare(stream, slots_ready=True)
        ans.prepare(stream, slots_ready=True)
        assert ans.prepared and not ans.layouts and not ans.blocks and not ans._private_payloads
        assert not ans._rejections and not _zero_selection_warnings(caplog)
        assert ans.gpu_bytes == controller.codec_bytes == 0 and not controller.block_map_cpu
        assert _ready_messages(caplog) == [
            "CPU-ANS ready device=cuda:0 compressed_blocks=0/0 raw_bytes=0 compressed_bytes=0 codec_gpu_bytes=0"
        ]
    finally:
        ans.close()
    assert not controller.host_pinner.registry


def test_prepare_requires_keyword_only_slot_readiness(transfer: CpuAnsTransfer) -> None:
    stream = Mock(spec=torch.cuda.Stream)
    with pytest.raises(TypeError, match="slots_ready"):
        transfer.prepare(stream)  # type: ignore[call-arg]
    with pytest.raises(TypeError, match="positional"):
        transfer.prepare(stream, True)  # type: ignore[call-arg]
    assert transfer.stream is None and not transfer.prepared


@pytest.mark.parametrize("follower", [False, True])
def test_prepare_trims_only_creator_cache_once_after_retirement(
    transfer: CpuAnsTransfer, monkeypatch: pytest.MonkeyPatch, follower: bool
) -> None:
    transfer.follower = follower
    calls = []
    monkeypatch.setattr(runtime, "AnsLibrary", Mock())
    monkeypatch.setattr(runtime, "validate_capacity", Mock())
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *_args: 0)
    monkeypatch.setattr(torch.cuda, "device", lambda *_args: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    for method in ("_calibrate", "_attach", "_admit_selected"):
        monkeypatch.setattr(transfer, method, Mock())
    monkeypatch.setattr(transfer, "_retire_raw", lambda: calls.append("retire"))
    monkeypatch.setattr(runtime, "_trim_pinned_cache", lambda: calls.append("trim"))
    stream = Mock(spec=torch.cuda.Stream)
    stream.device = torch.device("cuda:0")
    transfer.prepare(stream, slots_ready=True)
    transfer.prepare(stream, slots_ready=True)
    transfer.prepare(Mock(spec=torch.cuda.Stream), slots_ready=False)
    assert transfer.stream is stream
    assert calls == (["retire"] if follower else ["retire", "trim"])


@pytest.mark.parametrize("available", [False, True])
def test_cache_trim_feature_detection(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, available: bool
) -> None:
    empty_cache = Mock()
    monkeypatch.setattr(torch._C, "_host_emptyCache", empty_cache if available else None, raising=False)
    runtime._trim_pinned_cache()
    if available:
        empty_cache.assert_called_once_with()
    else:
        assert "cannot release retired PyTorch pinned-cache" in caplog.text


def test_binding_upload_is_cpu_under_non_cpu_default(monkeypatch: pytest.MonkeyPatch) -> None:
    upload = binding._Binding.__new__(binding._Binding)
    upload.tables = torch.empty(3, dtype=torch.int64, device="cpu")
    upload.stream = SimpleNamespace(device=torch.device("cpu"))
    monkeypatch.setattr(torch.cuda, "device", lambda *_args: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda *_args: nullcontext())
    monkeypatch.setattr(binding, "synchronize_transfer_stream", Mock())
    with torch.device("meta"):
        upload.upload([1, 2, 3])
    assert upload.tables.tolist() == [1, 2, 3]
    assert upload.upload_owner is None


def test_restore_is_cpu_under_non_cpu_default(monkeypatch: pytest.MonkeyPatch) -> None:
    decoder = Decoder.__new__(Decoder)
    output = torch.arange(32, dtype=torch.uint8, device="cpu")
    block = EncodedBlock(torch.empty(17, dtype=torch.uint8, device="cpu"), AnsMetadata(32, 17, (ByteRange(0, 17),), 1))
    decoder.targets = {"a": (block, output)}
    decoder.stream = SimpleNamespace(device=torch.device("cpu"), wait_stream=Mock())
    decoder.buffers = [torch.zeros(1, dtype=torch.int32, device="cpu")]
    monkeypatch.setattr(torch.cuda, "device", lambda *_args: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda *_args: nullcontext())
    monkeypatch.setattr(torch.cuda, "current_stream", Mock())
    monkeypatch.setattr(decoder, "enqueue", Mock())
    monkeypatch.setattr(decoder, "check", Mock())
    admit = Mock()
    with torch.device("meta"):
        restored = decoder.restore("a", admit)
    assert restored.device.type == "cpu" and codec.byte_equal(restored, output)
    admit.assert_called_once_with(32)
