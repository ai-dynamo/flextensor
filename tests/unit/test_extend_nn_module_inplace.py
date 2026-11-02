# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Cover in-place identity, live slots, manager rebinding, and class restoration."""

from __future__ import annotations

import copy
import gc
import io
import pickle  # noqa: S403 — round-tripping our own test objects
import weakref
from typing import Any, ClassVar
from unittest.mock import MagicMock

import pytest
import torch
import torch.nn.utils.prune as prune
from torch import nn

from flextensor.model_extension import (
    extend_nn_module,
    prepare_model,
    restore_model,
    restore_nn_module,
)
from flextensor.tensor_manager import ModelDict, TensorManager
from flextensor.utils import get_class_matched_module_paths


def _make_tensor_manager(*, traced: set[int] | None = None, materialized: torch.Tensor | None = None) -> Any:
    """Manager stub whose loader serves ``materialized`` for every traced tensor id."""
    tm = TensorManager.__new__(TensorManager)
    tm.is_traced_by_id = MagicMock()
    traced_ids = traced or set()
    tm.is_traced_by_id.side_effect = lambda tid: tid in traced_ids
    tm._replan_failed_reason = None
    tm.device_gpu = torch.device("cpu")
    tm.tensor_id_to_name_map = {}
    tm.tensor_layer_loader = MagicMock()
    tm.tensor_layer_loader.get.return_value = materialized
    return tm


class _Leaf(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))


class _Parent(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.bias = nn.Parameter(torch.zeros(2))
        self.child = _Leaf()


class _OptionalBias(nn.Module):
    """Mirrors vLLM's QKVParallelLinear, which registers ``bias`` as ``None``."""

    def __init__(self) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2))
        self.register_parameter("bias", None)
        self.register_buffer("scale", torch.ones(1))


# ---------------------------------------------------------------------------
# In-place contract
# ---------------------------------------------------------------------------


def test_extend_nn_module_returns_same_object() -> None:
    module = _Leaf()
    original_class = module.__class__

    extended = extend_nn_module(module, _make_tensor_manager())

    assert extended is module
    assert module.__class__ is not original_class
    assert issubclass(module.__class__, original_class)


def test_extend_nn_module_intercepts_parameter_reads() -> None:
    """Asserts the served tensor, not the descriptor type, so re-implementing
    interception via ``__getattr__`` would not spuriously fail."""
    module = _Leaf()
    materialized = torch.full((2,), 7.0)
    tm = _make_tensor_manager(traced={id(module.weight)}, materialized=materialized)

    extend_nn_module(module, tm)

    assert module.weight is materialized


def test_extend_nn_module_passes_through_untraced_parameter() -> None:
    module = _Leaf()
    original = module.weight
    extend_nn_module(module, _make_tensor_manager())

    assert module.weight is original


def test_extend_nn_module_is_idempotent() -> None:
    module = _Leaf()
    tm = _make_tensor_manager()

    extend_nn_module(module, tm)
    class_after_first = module.__class__

    extend_nn_module(module, tm)

    # Second call must NOT wrap the class again — no unbounded MRO growth.
    assert module.__class__ is class_after_first


def test_prepare_model_returns_same_object_and_extends_children() -> None:
    parent = _Parent()
    original_parent_class = parent.__class__
    original_child = parent.child
    original_child_class = original_child.__class__

    prepared = prepare_model(parent, _make_tensor_manager())

    assert prepared is parent
    assert parent.child is original_child
    assert parent.__class__ is not original_parent_class
    assert original_child.__class__ is not original_child_class
    assert issubclass(original_child.__class__, original_child_class)


def test_prepare_model_extends_deep_trees_module_lists_and_tied_modules() -> None:
    """The recursion no longer setattrs children back, so it relies on live traversal."""
    shared = _Leaf()

    class _Deep(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = nn.ModuleList([_Parent(), _Parent()])
            self.tied_a = shared
            self.tied_b = shared

    model = _Deep()
    prepare_model(model, _make_tensor_manager())

    assert model.tied_a is model.tied_b is shared
    for module in model.modules():
        assert "_flextensor_base_class" in module.__class__.__dict__, module


# ---------------------------------------------------------------------------
# Parameter re-registration
# ---------------------------------------------------------------------------


def test_getter_follows_reassigned_parameter() -> None:
    """Post-extension weight replacement (quantization, LoRA merge) must be visible.

    A getter closing over the extension-time tensor would silently run inference on
    pre-quantization weights.
    """
    module = _Leaf()
    extend_nn_module(module, _make_tensor_manager())

    replacement = nn.Parameter(torch.zeros(2))
    module.weight = replacement

    assert module.weight is replacement


def test_getter_returns_none_for_unset_optional_parameter() -> None:
    module = _OptionalBias()
    extend_nn_module(module, _make_tensor_manager())

    assert module.bias is None
    assert torch.equal(module.scale, torch.ones(1))


def test_shallow_copy_of_extended_module_serves_its_own_parameters() -> None:
    """A copy inherits the generated class; it must still read its own tensors."""
    original = _Leaf()
    extend_nn_module(original, _make_tensor_manager())

    duplicate = copy.copy(original)
    duplicate._parameters = dict(original._parameters)
    duplicate._parameters["weight"] = nn.Parameter(torch.full((2,), 5.0))

    assert duplicate.weight is not original.weight
    assert torch.equal(duplicate.weight, torch.full((2,), 5.0))


# ---------------------------------------------------------------------------
# ModelDict — the dict-shaped sibling of the getter path
# ---------------------------------------------------------------------------


def test_model_dict_follows_a_replaced_entry() -> None:
    """A construction-time ``id()`` snapshot would serve the loader's copy of the
    *previous* tensor, silently discarding the replacement."""
    original = torch.ones(2)
    replacement = torch.full((2,), 9.0)
    loader_copy_of_original = torch.full((2,), 111.0)

    tm = _make_tensor_manager(traced={id(original)}, materialized=loader_copy_of_original)
    tm.tensor_layer_loader.get.side_effect = lambda tid: (loader_copy_of_original if tid == id(original) else None)

    model = {"w": original}
    wrapper = ModelDict(tm, model)
    assert wrapper["w"] is loader_copy_of_original

    model["w"] = replacement

    assert wrapper["w"] is replacement


def test_model_dict_serves_a_traced_entry_through_the_loader() -> None:
    materialized = torch.full((2,), 7.0)
    original = torch.ones(2)
    tm = _make_tensor_manager(traced={id(original)}, materialized=materialized)

    assert ModelDict(tm, {"w": original})["w"] is materialized


def test_model_dict_preserves_custom_tensor_fields_after_replacement() -> None:
    original = torch.ones(2)
    original.scale = torch.tensor(2.0)
    original.label = "original"
    materialized = torch.full((2,), 7.0)
    replacement = torch.full((2,), 9.0)
    replacement.scale = torch.tensor(3.0)
    replacement.label = "replacement"
    tm = _make_tensor_manager(traced={id(original), id(replacement)}, materialized=materialized)
    tm.tensor_layer_loader.get.side_effect = lambda tid: (
        materialized if tid in {id(original), id(replacement)} else None
    )
    model = {"w": original}
    wrapper = ModelDict(tm, model)

    for tensor in (original, replacement):
        model["w"] = tensor
        loaded = wrapper["w"]
        assert loaded is materialized
        assert loaded.scale is tensor.scale
        assert loaded.label == tensor.label


@pytest.mark.parametrize("failure", ["no_loader", "no_get", "replan"])
def test_model_dict_and_module_getters_share_failure_diagnostics(failure: str) -> None:
    module = _Leaf()
    weight = module.weight
    tm = _make_tensor_manager(traced={id(weight)})
    tm.tensor_layer_loader = object() if failure == "no_get" else None
    if failure == "replan":
        tm._replan_failed_reason = "allocation failed"
    wrapper = ModelDict(tm, {"weight": weight})
    extend_nn_module(module, tm)

    with pytest.raises(RuntimeError) as module_error:
        _ = module.weight
    with pytest.raises(RuntimeError) as dict_error:
        _ = wrapper["weight"]
    assert str(dict_error.value) == str(module_error.value)


def test_model_dict_preserves_mixed_values_and_live_items() -> None:
    original = torch.ones(2)
    materialized = torch.full((2,), 7.0)
    metadata = object()
    model = {"w": original, "metadata": metadata, "optional": None}
    tm = _make_tensor_manager(traced={id(original)}, materialized=materialized)
    wrapper = ModelDict(tm, model)
    items = wrapper.items()

    assert wrapper["w"] is materialized
    assert wrapper["metadata"] is metadata
    assert wrapper["optional"] is None
    model["metadata"] = "replaced"
    assert wrapper["metadata"] == "replaced"
    assert dict(items)["metadata"] == "replaced"
    assert dict(items)["w"] is original


# ---------------------------------------------------------------------------
# Manager ownership
# ---------------------------------------------------------------------------


def test_restore_lets_the_tensor_manager_be_collected() -> None:
    """Restoring must drop the last reference to the manager.

    The accessors close over ``tensor_manager``, so anything that retains those
    closures beyond the generated class outlives ``restore_model`` and pins the
    manager, its loader and its host pins for the process lifetime. That happened
    once already: annotating the nested accessors made ``beartype_this_package``
    cache each per-slot closure in a process-global table, which no amount of
    restoring could clear. This is not GPU-specific, so it is pinned here rather
    than only in the 24 GB integration lane.
    """

    class _Manager:
        """Real object rather than a MagicMock, which caches and would never die."""

        replan_failure_reason = None
        device_gpu = torch.device("cpu")
        tensor_id_to_name_map: ClassVar[dict[int, str]] = {}
        tensor_layer_loader = None

        def is_traced_by_id(self, tensor_id: int) -> bool:
            return False

    model = _Parent()
    manager = _Manager()
    prepare_model(model, manager)
    manager_ref = weakref.ref(manager)

    restore_model(model)
    del manager
    gc.collect()

    assert manager_ref() is None, "TensorManager remains strongly referenced after restore_model()"


def test_reextending_with_a_different_manager_rebinds_getters() -> None:
    """release() + re-offload() must not leave getters bound to the dead manager."""
    module = _Leaf()
    weight_id = id(module.weight)

    first = _make_tensor_manager(traced={weight_id}, materialized=torch.full((2,), 1.0))
    extend_nn_module(module, first)

    second_tensor = torch.full((2,), 2.0)
    second = _make_tensor_manager(traced={weight_id}, materialized=second_tensor)
    extend_nn_module(module, second)

    assert module.weight is second_tensor
    first.tensor_layer_loader.get.assert_not_called()


def test_reextending_with_a_different_manager_keeps_one_subclass_layer() -> None:
    """Rebinding must restore-then-extend, not stack another subclass on the MRO."""
    module = _Leaf()
    extend_nn_module(module, _make_tensor_manager())
    depth = len(type(module).__mro__)

    extend_nn_module(module, _make_tensor_manager())

    assert len(type(module).__mro__) == depth


# ---------------------------------------------------------------------------
# Restore
# ---------------------------------------------------------------------------


def test_restore_nn_module_reverts_class_and_interception() -> None:
    module = _Leaf()
    original_class = module.__class__
    materialized = torch.full((2,), 7.0)
    tm = _make_tensor_manager(traced={id(module.weight)}, materialized=materialized)
    extend_nn_module(module, tm)

    restored = restore_nn_module(module)

    assert restored is module
    assert module.__class__ is original_class
    assert module.weight is not materialized


def test_restore_nn_module_is_a_noop_for_unextended_modules() -> None:
    module = _Leaf()
    original_class = module.__class__

    assert restore_nn_module(module) is module
    assert module.__class__ is original_class


def test_restore_model_makes_the_model_picklable_again() -> None:
    """The generated subclass is not importable, so pickling must fail until restored."""
    parent = _Parent()
    prepare_model(parent, _make_tensor_manager())

    with pytest.raises((pickle.PicklingError, AttributeError, TypeError)):
        pickle.dumps(parent)

    restore_model(parent)

    assert type(pickle.loads(pickle.dumps(parent))) is _Parent  # noqa: S301 — our own object
    assert type(parent) is _Parent
    assert type(parent.child) is _Leaf


def test_prepare_and_restore_model_handle_dict_shaped_models() -> None:
    model = {"a": _Leaf(), "b": _Parent()}

    prepare_model(model, _make_tensor_manager())

    assert type(model["a"]) is not _Leaf, "the dict branch of _walk_modules must extend values"
    assert type(model["b"].child) is not _Leaf, "and recurse into their children"

    restore_model(model)

    assert type(model["a"]) is _Leaf
    assert type(model["b"]) is _Parent
    assert type(model["b"].child) is _Leaf


# ---------------------------------------------------------------------------
# Failure paths
# ---------------------------------------------------------------------------


class _BlockClassSwap(_Leaf):
    """Rejects ``__class__`` assignment, standing in for a C extension type."""

    @property
    def __class__(self):  # type: ignore[override]
        return _BlockClassSwap

    @__class__.setter
    def __class__(self, value):
        raise TypeError("__class__ assignment: layouts differ")


def test_extend_nn_module_type_error_names_the_module_and_gives_a_hint() -> None:
    """A rejected ``__class__`` swap must identify the module and suggest a way out.

    The swap onto ``_BlockClassSwap`` itself succeeds because it resolves
    ``_Leaf``'s (i.e. ``object``'s) ``__class__`` setter; only once ``type(module)``
    is ``_BlockClassSwap`` is the blocking setter consulted.
    """
    module = _Leaf()
    module.__class__ = _BlockClassSwap  # type: ignore[assignment]

    with pytest.raises(TypeError, match=r"_BlockClassSwap.*profile_mode='torch_function'"):
        extend_nn_module(module, _make_tensor_manager())


def test_prepare_model_rolls_back_when_a_child_rejects_the_swap() -> None:
    """A partial walk would leave the caller's own model half-extended."""

    class _MixedParent(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ok = _Leaf()
            self.bad = _Leaf()

    model = _MixedParent()
    model.bad.__class__ = _BlockClassSwap  # type: ignore[assignment]

    with pytest.raises(TypeError):
        prepare_model(model, _make_tensor_manager())

    assert type(model) is _MixedParent
    assert type(model.ok) is _Leaf


def test_prepare_model_rolls_back_when_subclass_creation_raises() -> None:
    """Third-party metaclasses can fail before ``__class__`` assignment."""

    class _RejectGeneratedSubclass(type):
        def __new__(mcls, name, bases, namespace, **kwargs):
            if "_flextensor_base_class" in namespace:
                raise RuntimeError("generated subclass rejected")
            return super().__new__(mcls, name, bases, namespace, **kwargs)

    class _RejectExtension(_Leaf, metaclass=_RejectGeneratedSubclass):
        pass

    model = nn.Sequential(_Leaf(), _RejectExtension())

    with pytest.raises(RuntimeError, match="generated subclass rejected"):
        prepare_model(model, _make_tensor_manager())

    assert type(model) is nn.Sequential
    assert type(model[0]) is _Leaf


def test_getter_reports_failed_replan_instead_of_a_none_loader_attribute_error() -> None:
    module = _Leaf()
    tm = _make_tensor_manager(traced={id(module.weight)})
    tm._replan_failed_reason = "OutOfMemoryError: CUDA out of memory"
    tm.tensor_layer_loader = None
    extend_nn_module(module, tm)

    with pytest.raises(RuntimeError, match=r"failed strategy re-plan.*CUDA out of memory"):
        _ = module.weight


def test_getter_reports_loader_without_get_instead_of_attribute_error() -> None:
    """Block loaders expose no ``get()``; the diagnostic must say so, not AttributeError."""
    module = _Leaf()
    tm = _make_tensor_manager(traced={id(module.weight)})
    tm.tensor_layer_loader = object()
    extend_nn_module(module, tm)

    with pytest.raises(RuntimeError, match=r"exposes no get\(\)"):
        _ = module.weight


@pytest.mark.parametrize("dictionary", [False, True])
def test_materialization_tracks_loader_changes_and_failed_replans(dictionary: bool) -> None:
    module = _Leaf()
    weight = module.weight
    first_copy = torch.full_like(weight, 2.0)
    tm = _make_tensor_manager(traced={id(weight)}, materialized=first_copy)
    wrapper = ModelDict(tm, {"weight": weight})
    extend_nn_module(module, tm)

    def read():
        return wrapper["weight"] if dictionary else module.weight

    assert read() is first_copy
    old_loader = weakref.ref(tm.tensor_layer_loader)
    second_copy = torch.full_like(weight, 3.0)
    tm.tensor_layer_loader = MagicMock()
    tm.tensor_layer_loader.get.return_value = second_copy
    gc.collect()
    assert old_loader() is None, "cached dispatch must not retain a replaced loader"
    assert read() is second_copy

    # A rebuild can fail after installing a loader and serving a tensor.
    tm._replan_failed_reason = "allocation failed after installing loader"
    with pytest.raises(RuntimeError, match=r"failed strategy re-plan.*allocation failed"):
        read()
    tm.clear_replan_state()
    assert read() is second_copy

    tm.tensor_layer_loader = None
    with pytest.raises(RuntimeError, match="no loader is active"):
        read()
    tm.tensor_layer_loader = object()
    with pytest.raises(RuntimeError, match=r"exposes no get\(\)"):
        read()


def test_getter_refreshes_custom_fields_without_retaining_replaced_parameter() -> None:
    module = _Leaf()
    original = module.weight
    original.scale = 2.0
    served = torch.ones(2)
    tm = _make_tensor_manager(traced={id(original)}, materialized=served)
    extend_nn_module(module, tm)
    assert module.weight.scale == 2.0
    original_ref = weakref.ref(original)

    replacement = nn.Parameter(torch.zeros(2))
    replacement.label = "replacement"
    module.weight = replacement
    tm.is_traced_by_id.side_effect = lambda tid: tid == id(replacement)
    tm.tensor_layer_loader.get.return_value = torch.zeros(2)
    del original
    gc.collect()
    assert original_ref() is None
    assert module.weight.label == "replacement"
    assert not hasattr(module.weight, "scale")
    replacement.label = "updated"
    assert module.weight.label == "updated"


def test_getter_does_not_silently_fall_back_when_resolution_raises() -> None:
    """An AttributeError inside the getter would be swallowed by nn.Module.__getattr__.

    Python cannot distinguish "property raised AttributeError" from "attribute
    missing", so the fallback would hand back the raw offloaded parameter and
    produce wrong numerics with no error at all.
    """
    module = _Leaf()
    weight_id = id(module.weight)

    class _ManagerMissingAttribute:
        """Stands in for any manager state the getter reads that isn't set up."""

        def is_traced_by_id(self, tid: int) -> bool:
            return tid == weight_id

        @property
        def replan_failure_reason(self) -> str | None:
            raise AttributeError("_replan_failed_reason")

    extend_nn_module(module, _ManagerMissingAttribute())

    with pytest.raises(RuntimeError, match="raised AttributeError"):
        _ = module.weight


# ---------------------------------------------------------------------------
# Slot lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("starts_as_buffer", [False, True])
@pytest.mark.parametrize("prepare_again", [False, True])
def test_getter_follows_slot_between_parameter_and_buffer(starts_as_buffer: bool, prepare_again: bool) -> None:
    """Re-registering a weight in the other container must still use the loader."""
    module = nn.Module()
    if starts_as_buffer:
        module.register_buffer("weight", torch.ones(2))
    else:
        module.register_parameter("weight", nn.Parameter(torch.ones(2)))
    tm = _make_tensor_manager()
    extend_nn_module(module, tm)

    del module.weight
    replacement = torch.zeros(2) if not starts_as_buffer else nn.Parameter(torch.zeros(2))
    if starts_as_buffer:
        module.register_parameter("weight", replacement)
    else:
        module.register_buffer("weight", replacement)
    served = torch.full((2,), 9.0)
    tm.is_traced_by_id.side_effect = lambda tid: tid == id(replacement)
    tm.tensor_layer_loader.get.return_value = served
    if prepare_again:
        extend_nn_module(module, tm)

    assert module.weight is served
    tm.tensor_layer_loader.get.assert_called_once_with(id(replacement))
    restore_nn_module(module)
    assert module.weight is replacement


def test_deregistered_slot_behaves_like_a_missing_attribute() -> None:
    """``del module.weight`` must not leak a ``KeyError`` out of the property.

    The property outlives the container entry, so an unguarded lookup raises
    ``KeyError`` — which escapes ``hasattr`` and 3-arg ``getattr`` too, breaking
    two load-bearing Python contracts that modelling code relies on everywhere
    (``torch.nn.utils.prune`` and ``weight_norm`` both deregister the slot).
    """
    module = _Leaf()
    extend_nn_module(module, _make_tensor_manager())

    del module.weight

    assert hasattr(module, "weight") is False
    assert getattr(module, "weight", "default") == "default"
    with pytest.raises(AttributeError):
        _ = module.weight


def test_prune_style_deregister_and_reregister_round_trips() -> None:
    """The idiom torch.nn.utils.prune uses: drop the parameter, serve it from a plain attr."""
    module = _Leaf()
    extend_nn_module(module, _make_tensor_manager())

    del module.weight
    # What prune does next: re-materialize the value as a plain attribute.
    replacement = torch.full((2,), 3.0)
    module.weight = replacement
    assert module.weight is replacement

    # And what prune.remove does last.
    del module.weight
    assert hasattr(module, "weight") is False


def test_torch_prune_round_trips_on_an_extended_module() -> None:
    """End-to-end with the real API, which del/setattr/delattr the intercepted slot.

    Under the previous revision this raised ``KeyError: 'weight'`` from inside
    ``register_parameter``, because the property outlived the container entry.
    """
    module = nn.Linear(4, 4)
    extend_nn_module(module, _make_tensor_manager())

    prune.l1_unstructured(module, name="weight", amount=0.5)
    assert int((module.weight == 0).sum()) == 8

    prune.remove(module, "weight")
    assert isinstance(module.weight, nn.Parameter)
    assert module(torch.randn(2, 4)).shape == (2, 4)


def test_reextending_with_same_manager_covers_slots_added_since() -> None:
    """prepare_model runs twice per cycle; parameters registered in between need getters.

    vLLM's ``process_weights_after_loading`` registers quantization tensors between the
    profile and inference passes. A guard that returns early on the second call would
    leave those slots with no property, silently reading the raw offloaded tensor.
    """
    module = _Leaf()
    tm = _make_tensor_manager()
    extend_nn_module(module, tm)
    subclass = type(module)

    late = nn.Parameter(torch.ones(3))
    module.register_parameter("weight_scale", late)
    served = torch.full((3,), 9.0)
    tm.is_traced_by_id.side_effect = lambda tid: tid == id(late)
    tm.tensor_layer_loader.get.return_value = served

    extend_nn_module(module, tm)

    assert type(module) is subclass, "no new subclass layer"
    assert module.weight_scale is served


def test_getter_reports_a_missing_loader_distinctly_from_one_without_get() -> None:
    """A failed loader build must not be misreported as 'getters outlived the profile'."""
    module = _Leaf()
    tm = _make_tensor_manager(traced={id(module.weight)})
    tm.tensor_layer_loader = None
    extend_nn_module(module, tm)

    with pytest.raises(RuntimeError, match="no loader is active"):
        _ = module.weight


def test_missing_field_cache_is_not_served_to_a_different_tensor() -> None:
    """The cache is keyed by ``id``; a recycled address must not inherit stale fields."""
    from flextensor.model_extension import _materialize_traced_tensor

    class _Custom(torch.Tensor):
        pass

    first = _Custom(torch.ones(2))
    first.scale = torch.ones(1)
    cache: dict = {}
    tm = _make_tensor_manager(traced={id(first)}, materialized=torch.zeros(2))
    _materialize_traced_tensor(first, id(first), tm, "weight", cache)
    assert cache and next(iter(cache.values()))[1] == ["scale"]

    # Forge the collision an address reuse would produce: same key, different object.
    plain = torch.ones(2)
    tm.tensor_layer_loader.get.return_value = torch.zeros(2)  # a fresh materialized tensor
    out = _materialize_traced_tensor(plain, next(iter(cache)), tm, "weight", cache)

    assert out is not None
    assert not hasattr(out, "scale"), "stale field list must not be applied to a new tensor"


def test_prepare_model_rollback_keeps_getters_from_an_earlier_pass() -> None:
    """Only this call's extensions are rolled back; a prior successful pass survives."""

    class _Parent2(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ok = _Leaf()

    model = _Parent2()
    tm = _make_tensor_manager()
    prepare_model(model, tm)
    extended_ok_class = type(model.ok)

    model.bad = _Leaf()
    model.bad.__class__ = _BlockClassSwap  # type: ignore[assignment]

    with pytest.raises(TypeError):
        prepare_model(model, tm)

    assert type(model.ok) is extended_ok_class, "earlier pass must keep its getters"


def test_prepare_model_failed_rebind_restores_the_previous_manager() -> None:
    """A failed manager handoff must leave the earlier working getters intact."""
    model = _Parent()
    weight_id = id(model.child.weight)
    first_value = torch.full((2,), 1.0)
    first = _make_tensor_manager(traced={weight_id}, materialized=first_value)
    prepare_model(model, first)

    model.bad = _Leaf()
    model.bad.__class__ = _BlockClassSwap  # type: ignore[assignment]
    second = _make_tensor_manager(traced={weight_id}, materialized=torch.full((2,), 2.0))

    with pytest.raises(TypeError):
        prepare_model(model, second)

    assert model.child.weight is first_value


def test_restore_preserves_parametrization_and_releases_inherited_getters() -> None:
    module = nn.Linear(4, 4)
    tm = _make_tensor_manager()
    manager_ref = weakref.ref(tm)
    extend_nn_module(module, tm)
    nn.utils.parametrizations.weight_norm(module)
    parametrized_class = type(module)
    x = torch.randn(2, 4)
    expected = module(x).detach().clone()

    # A second prepare pass must reuse the inherited extension.
    extend_nn_module(module, tm)
    assert type(module) is parametrized_class
    restore_nn_module(module)
    del tm
    gc.collect()

    assert manager_ref() is None
    assert type(module) is parametrized_class
    assert module.bias is module._parameters["bias"]
    torch.testing.assert_close(module(x), expected)
    nn.utils.parametrize.remove_parametrizations(module, "weight")
    assert type(module) is nn.Linear
    torch.testing.assert_close(module(x), expected)


def test_restore_then_remove_parametrization_allows_whole_module_serialization() -> None:
    module = nn.Linear(4, 4)
    extend_nn_module(module, _make_tensor_manager())
    nn.utils.parametrize.register_parametrization(module, "weight", nn.Identity())
    restore_nn_module(module)
    nn.utils.parametrize.remove_parametrizations(module, "weight")

    assert type(module) is nn.Linear
    stream = io.BytesIO()
    torch.save(module, stream)
    stream.seek(0)
    restored = torch.load(stream, weights_only=False)  # Our own serialized module.
    x = torch.randn(2, 4)
    torch.testing.assert_close(restored(x), module(x))


def test_restore_neutralizes_extension_when_base_assignment_is_rejected() -> None:
    class FixedBases(type):
        def __setattr__(cls, name, value):
            if name == "__bases__":
                raise TypeError("base layout is fixed")
            super().__setattr__(name, value)

    class FixedLinear(nn.Linear, metaclass=FixedBases):
        pass

    module = FixedLinear(4, 4)
    tm = _make_tensor_manager()
    manager_ref = weakref.ref(tm)
    extend_nn_module(module, tm)
    nn.utils.parametrizations.weight_norm(module)
    original_mro = type(module).__mro__
    x = torch.randn(2, 4)
    expected = module(x).detach().clone()

    restore_nn_module(module)
    del tm
    gc.collect()

    assert manager_ref() is None
    assert type(module).__mro__ == original_mro
    assert module.bias is module._parameters["bias"]
    torch.testing.assert_close(module(x), expected)


def test_failed_handoff_restores_inherited_getters_and_owner() -> None:
    model = _Parent()
    first_value = torch.full((2,), 7.0)
    first = _make_tensor_manager(traced={id(model.child.weight)}, materialized=first_value)
    prepare_model(model, first)

    class LaterSubclass(type(model.child)):
        pass

    model.child.__class__ = LaterSubclass
    previous_mro = type(model.child).__mro__
    model.bad = _Leaf()
    model.bad.__class__ = _BlockClassSwap  # type: ignore[assignment]
    second = _make_tensor_manager()
    second_ref = weakref.ref(second)

    with pytest.raises(TypeError):
        prepare_model(model, second)
    del second
    gc.collect()

    assert second_ref() is None
    assert type(model.child) is LaterSubclass
    assert type(model.child).__mro__ == previous_mro
    assert model.child.weight is first_value
    restore_nn_module(model.child)
    assert model.child.weight is model.child._parameters["weight"]


def test_restore_keeps_third_party_replacement_of_an_owned_descriptor() -> None:
    module = _Leaf()
    tm = _make_tensor_manager()
    extend_nn_module(module, tm)
    extension = type(module)
    replacement = torch.full((2,), 9.0)
    extension.weight = property(lambda _: replacement)

    class LaterSubclass(extension):
        pass

    module.__class__ = LaterSubclass
    restore_nn_module(module)

    assert module.weight is replacement


def test_prepare_model_does_not_swap_the_class_of_a_compiled_wrapper() -> None:
    """Dynamo does exact-type checks on OptimizedModule; swapping its class breaks them."""
    inner = _Leaf()
    compiled = torch.compile(inner, backend="eager")
    original_type = type(compiled)

    prepare_model(compiled, _make_tensor_manager())

    assert type(compiled) is original_type, "the wrapper itself must be left alone"
    assert type(inner) is not _Leaf, "but the wrapped module is extended"

    restore_model(compiled)
    assert type(inner) is _Leaf


# ---------------------------------------------------------------------------
# Backwards-compatible import surface
# ---------------------------------------------------------------------------


def test_model_extension_helpers_stay_importable_from_tensor_manager() -> None:
    """The extraction must not move names out from under existing callers.

    ``extend_nn_module`` was public on ``flextensor.tensor_manager`` in v0.3, and the
    changelog promises all four names keep working from there. They are imported into
    that module purely for the re-export, so an automated unused-import cleanup silently
    breaks them — which is exactly what happened once.
    """
    import flextensor.model_extension as me
    import flextensor.tensor_manager as tm

    for name in ("extend_nn_module", "restore_nn_module", "prepare_model", "restore_model"):
        assert getattr(tm, name, None) is getattr(me, name), name


def test_class_patterns_distinguish_nested_classes_after_extension_and_rebind() -> None:
    class Linear(nn.Linear):
        pass

    model = nn.ModuleList([nn.Linear(2, 2), Linear(2, 2)])
    nested_pattern = f"{Linear.__module__}.{Linear.__qualname__}"
    first = _make_tensor_manager()
    second = _make_tensor_manager()
    try:
        for manager in (first, second):
            prepare_model(model, manager)
            assert get_class_matched_module_paths(model, ["torch.nn.*.Linear"]) == {"0"}
            assert get_class_matched_module_paths(model, [nested_pattern]) == {"1"}
            assert get_class_matched_module_paths(model, ["Linear"]) == {"0", "1"}
    finally:
        restore_model(model)
    assert type(model[0]) is nn.Linear
    assert type(model[1]) is Linear
