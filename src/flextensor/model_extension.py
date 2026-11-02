# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Extend module trees in place with offload-aware parameter/buffer getters.

``prepare_model`` installs generated subclasses; ``restore_model`` removes them.
Public helpers remain re-exported from ``tensor_manager``."""

import contextlib
import logging
import weakref
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, Any, NoReturn, cast

import torch

from flextensor.compiler_utils import is_torch_compiled_module
from flextensor.helpers import format_tensor_id_hint

if TYPE_CHECKING:
    # Static-only shapes keep beartype checks off the weight-read path.
    TensorFieldCache = dict[int, tuple[weakref.ReferenceType[torch.Tensor], list[str]]]
    SlotAccessors = tuple[
        Callable[[torch.nn.Module], Any],
        Callable[[torch.nn.Module, Any], None],
        Callable[[torch.nn.Module], None],
    ]

logger = logging.getLogger(__name__)


def _apply_missing_field(tensor_ref, new_tensor, missing_field, tensor_manager):
    # type: (torch.Tensor, torch.Tensor, str, Any) -> None
    """Copy one custom attribute from the source tensor onto its materialized copy.

    ``tensor_manager`` is ``Any`` throughout this module: its concrete type is
    ``TensorManager``, which cannot be imported here without a cycle.
    """
    field = getattr(tensor_ref, missing_field)
    if isinstance(field, torch.Tensor):
        field_id = id(field)
        new_tensor_field = tensor_manager.tensor_layer_loader.get(field_id)
        if new_tensor_field is None:
            # Inner field not loaded yet, move it to the same device as parent tensor
            new_tensor_field = field.to(device=new_tensor.device) if field.device != new_tensor.device else field
        setattr(new_tensor, missing_field, new_tensor_field)
    else:
        setattr(new_tensor, missing_field, field)


class _SlotDeregisteredError(AttributeError):
    """Missing slot; preserve normal ``hasattr`` / ``getattr`` fallback."""


_BASE_TENSOR_FIELDS = frozenset(dir(torch.Tensor))
_SLOT_MISSING = object()


def _missing_tensor_fields(tensor):
    # type: (torch.Tensor) -> list[str]
    """Return the tensor's custom public attributes that plain ``torch.Tensor`` lacks."""
    return [f for f in (set(dir(tensor)) - _BASE_TENSOR_FIELDS) if not f.startswith("_")]


def _checked_loader_get(tensor_manager, attr_name):
    # type: (Any, str) -> Callable[[int], torch.Tensor | None]
    """Diagnose an unavailable loader on the cold path, before accessing offloaded storage."""
    failure = tensor_manager.replan_failure_reason
    if failure is not None:
        msg = (
            f"FlexTensor: parameter access after a failed strategy re-plan ({failure}). "
            "The manager holds no usable loader; inference results would be undefined. "
            "Restart the process and re-run offload()."
        )
        raise RuntimeError(msg)

    loader = tensor_manager.tensor_layer_loader
    if loader is None:
        msg = (
            f"FlexTensor: no loader is active, so parameter {attr_name!r} cannot be served. "
            "The inference loader build most likely failed (check the log for the underlying "
            "error, commonly a GPU OOM); FlexTensor cannot continue in this state."
        )
        raise RuntimeError(msg)
    loader_get = getattr(loader, "get", None)
    if loader_get is None:
        msg = (
            f"FlexTensor: loader {type(loader).__name__} exposes no get(), so the property getters "
            f"installed for profiling cannot serve parameter {attr_name!r}. This indicates the profile-phase "
            "getters were not stripped before inference; please report this as a FlexTensor bug."
        )
        raise RuntimeError(msg)

    return cast("Callable[[int], torch.Tensor | None]", loader_get)


def _materialize_traced_tensor(tensor, tensor_id, tensor_manager, attr_name, missing_fields_by_id):
    # type: (torch.Tensor, int, Any, str, TensorFieldCache) -> torch.Tensor | None
    """Ask the loader for the resident copy of a traced tensor, or ``None`` if it holds none.

    Raises ``RuntimeError`` when the manager is unusable: failed re-plan, no active
    loader, or a loader with no ``get()`` (profile getters that outlived the profile).
    """
    loader_get = tensor_manager._tensor_loader_get  # noqa: SLF001 - manager-owned dispatch cache
    if loader_get is None:
        loader_get = _checked_loader_get(tensor_manager, attr_name)
    new_tensor: torch.Tensor | None = loader_get(tensor_id)
    if new_tensor is None:
        return None

    # Guard against CPython reusing a dead tensor's ID.
    cached = missing_fields_by_id.get(tensor_id)
    if cached is not None and cached[0]() is tensor:
        missing_fields = cached[1]
    else:
        missing_fields = _missing_tensor_fields(tensor)
        with contextlib.suppress(TypeError):  # not weak-referenceable; recompute next time
            missing_fields_by_id[tensor_id] = (weakref.ref(tensor), missing_fields)
    for missing_field in missing_fields:
        _apply_missing_field(tensor, new_tensor, missing_field, tensor_manager)
    return new_tensor


def _reraise_getter_attribute_error(attr_name: str, error: AttributeError) -> NoReturn:
    """Prevent ``nn.Module.__getattr__`` from silently returning raw offloaded tensors."""
    msg = (
        f"FlexTensor: resolving parameter {attr_name!r} raised AttributeError ({error}). "
        "Reported as RuntimeError so nn.Module.__getattr__ cannot silently fall back to "
        "the offloaded tensor. If this AttributeError comes from your own tensor subclass "
        "or custom loader, fix it there; otherwise please report it as a FlexTensor bug."
    )
    raise RuntimeError(msg) from error


def _delete_plain_slot(module, attr_name):
    # type: (torch.nn.Module, str) -> None
    """Delete the plain-attribute form of a deregistered slot (``prune.remove``)."""
    if attr_name in module.__dict__:
        del module.__dict__[attr_name]
        return
    raise _SlotDeregisteredError(attr_name)


def _read_deregistered_slot(module, attr_name):
    # type: (torch.nn.Module, str) -> Any
    """Read a plain attribute left by pruning, or report a missing slot."""
    if attr_name in module.__dict__:
        # Re-materialized as a plain attribute — what prune / weight_norm do next.
        return module.__dict__[attr_name]
    raise _SlotDeregisteredError(attr_name)


def _resolve_unloaded_tensor(tensor, tensor_id, tensor_manager):
    # type: (torch.Tensor, int, Any) -> torch.Tensor
    """Return a live tensor, promoting cross-layer reads that the loader did not serve."""
    if isinstance(tensor_manager.device_gpu, torch.device) and tensor.device != tensor_manager.device_gpu:
        _promote_cross_layer_tensor(tensor, tensor_id, tensor_manager)
    return tensor


def _promote_cross_layer_tensor(tensor, tensor_id, tensor_manager):
    # type: (torch.Tensor, int, Any) -> None
    """Make a cross-layer tensor GPU-resident and exclude its copy from trap timing.

    Log the first promotion; inference and restored profiles skip profile-time reporting.
    ``prepare_infer_mode`` removes observed cross-references from layer statistics."""
    if tensor_id not in tensor_manager.observed_cross_refs:
        logger.warning(
            "Cross-layer tensor access: %s was read outside its owning layer and is now "
            "permanently GPU-resident (offload coverage reduced by %.2f MiB). "
            "Check include_patterns, or seed the dependency so the tensor is traced.",
            format_tensor_id_hint({tensor_id}, tensor_manager.tensor_id_to_name_map),
            tensor.nbytes / (1024 * 1024),
        )
    try:
        tensor.data = tensor.data.to(device=tensor_manager.device_gpu)
    except torch.cuda.OutOfMemoryError as e:
        raise torch.cuda.OutOfMemoryError(
            f"Out of GPU memory promoting cross-layer tensor "
            f"{format_tensor_id_hint({tensor_id}, tensor_manager.tensor_id_to_name_map)} "
            f"({tensor.nbytes / (1024 * 1024):.2f} MiB) to {tensor_manager.device_gpu}. "
            f"This tensor is read outside its owning layer, so it cannot stay offloaded. "
            f"Lower max_gpu_mem_fraction or exclude it via exclude_patterns."
        ) from e
    tensor_manager.observed_cross_refs.add(tensor_id)
    tensor_manager.traced_tensors.discard(tensor_id)
    tensor_manager.mark_current_trap_tainted()


def _make_tensor_getter(attr_name, container_name, tensor_manager):  # noqa: C901 - keep resident reads inline
    # type: (str, str, Any) -> SlotAccessors
    """Build accessors for a live parameter/buffer slot.

    Resolve replacements on every read; weakrefs guard cached fields against ID reuse.
    Keep accessor signatures in type comments: beartype caches annotated closures,
    pinning their manager and loader after release. ``no_type_check`` also gets cached."""

    cached_tensor_ref = None  # type: weakref.ReferenceType[torch.Tensor] | None
    cached_fields = []  # type: list[str]

    def getter(_self):  # noqa: C901 - avoid extra calls on every weight read
        # type: (torch.nn.Module) -> Any
        nonlocal cached_tensor_ref, cached_fields
        try:
            tensor = getattr(_self, container_name).get(attr_name, _SLOT_MISSING)
            if tensor is _SLOT_MISSING:
                other_container = "_buffers" if container_name == "_parameters" else "_parameters"
                tensor = getattr(_self, other_container).get(attr_name, _SLOT_MISSING)
                if tensor is _SLOT_MISSING:
                    return _read_deregistered_slot(_self, attr_name)
            if tensor is None:
                return None
            tensor_id = id(tensor)
            if not tensor_manager.is_traced_by_id(tensor_id):
                return tensor
            loader_get = tensor_manager._tensor_loader_get  # noqa: SLF001 - manager-owned dispatch cache
            if loader_get is None:
                loader_get = _checked_loader_get(tensor_manager, attr_name)
            new_tensor = loader_get(tensor_id)
            if new_tensor is None:
                return _resolve_unloaded_tensor(tensor, tensor_id, tensor_manager)
            # Keep only the last slot's metadata; never retain a replaced parameter.
            if cached_tensor_ref is None or cached_tensor_ref() is not tensor:
                cached_fields = _missing_tensor_fields(tensor)
                cached_tensor_ref = weakref.ref(tensor)
            for field in cached_fields:
                _apply_missing_field(tensor, new_tensor, field, tensor_manager)
            return new_tensor
        except _SlotDeregisteredError:
            # Deliberate: let nn.Module.__getattr__ report it as a normal missing attribute.
            raise
        except AttributeError as e:
            _reraise_getter_attribute_error(attr_name, e)

    def setter(_self, value):
        # type: (torch.nn.Module, Any) -> None
        # nn.Module handles registered slots; pruning needs plain-attribute writes.
        _self.__dict__[attr_name] = value

    def deleter(_self):
        # type: (torch.nn.Module) -> None
        # Registered slots bypass this; prune.remove deletes the plain attribute.
        _delete_plain_slot(_self, attr_name)

    return getter, setter, deleter


def _install_slot_properties(module: torch.nn.Module, module_class: type[torch.nn.Module], tensor_manager: Any) -> None:
    """Install properties for parameter/buffer slots not yet covered."""
    installed = module_class.__dict__["_flextensor_slot_properties"]
    for container_name in ("_parameters", "_buffers"):
        for name in getattr(module, container_name, {}):
            if isinstance(module_class.__dict__.get(name), property):
                continue
            accessors = _make_tensor_getter(name, container_name, tensor_manager)
            descriptor = property(*accessors)
            setattr(module_class, name, descriptor)
            installed[name] = descriptor


def _extension_class(module: torch.nn.Module) -> type[torch.nn.Module] | None:
    """Find the active extension even beneath a third-party subclass."""
    return next((cls for cls in type(module).__mro__ if "_flextensor_manager_ref" in cls.__dict__), None)


def _splice_extension_base(module: torch.nn.Module, extension: type[torch.nn.Module]) -> None:
    """Remove an unmodified generated base when Python permits rebasing its children."""
    installed = extension.__dict__["_flextensor_slot_properties"]
    generated_names = {
        "__module__",
        "__doc__",
        "_flextensor_base_class",
        "_flextensor_manager_ref",
        "_flextensor_slot_properties",
    } | installed.keys()
    if extension.__dict__.keys() - generated_names or any(
        extension.__dict__.get(name) is not descriptor for name, descriptor in installed.items()
    ):
        # Keep behavior added directly to the generated class by a third party.
        return
    changed: list[tuple[type, tuple[type, ...]]] = []
    try:
        for child in type(module).__mro__:
            bases = child.__bases__
            if extension in bases:
                child.__bases__ = tuple(extension.__bases__[0] if base is extension else base for base in bases)
                changed.append((child, bases))
    except TypeError:
        for child, bases in reversed(changed):
            child.__bases__ = bases
        # Incompatible layouts retain an inert base, with no manager references.


def extend_nn_module(module: torch.nn.Module, tensor_manager: Any, *, in_place: bool = True) -> torch.nn.Module:
    """Extend direct parameter/buffer access in place; return the same module.

    Reuse the subclass for the same manager, adding new slots. Rebind for a new
    manager. Restoration drops the getters' strong manager reference, preserving
    any third-party subclass added later. ``in_place`` is accepted but ignored.

    Raises:
        TypeError: If the module layout rejects subclass assignment."""
    extension = _extension_class(module)
    if extension is not None:
        owner_ref = extension.__dict__["_flextensor_manager_ref"]
        if owner_ref() is tensor_manager:
            # Cover new slots without nesting generated subclasses.
            _install_slot_properties(module, extension, tensor_manager)
            return module
        # Drop the previous manager's getters before rebinding.
        restore_nn_module(module)

    base_class = module.__class__
    module_class: type[torch.nn.Module] = type(
        base_class.__name__,
        (base_class,),
        {
            # Keep qualified class patterns stable while this subclass is installed.
            "__module__": base_class.__module__,
            "__qualname__": base_class.__qualname__,
            "_flextensor_base_class": base_class,
            "_flextensor_manager_ref": weakref.ref(tensor_manager),
            "_flextensor_slot_properties": {},
        },
    )
    _install_slot_properties(module, module_class, tensor_manager)

    try:
        module.__class__ = module_class
    except TypeError as e:
        qualname = f"{base_class.__module__}.{base_class.__qualname__}"
        raise TypeError(
            f"Failed to swap __class__ on module of type {qualname}: {e}. "
            "This happens for C extension types that restrict __class__ assignment, and for classes "
            "whose instance layout (e.g. __slots__) is incompatible with subclassing. "
            "Consider using profile_mode='torch_function' or excluding this module from FlexTensor management."
        ) from e

    return module


def restore_nn_module(module: torch.nn.Module) -> torch.nn.Module:
    """Remove our getters, preserving third-party subclasses added after extension."""
    extension = _extension_class(module)
    if extension is None:
        return module
    if type(module) is extension:
        module.__class__ = extension.__dict__["_flextensor_base_class"]
    else:
        # Preserve parametrization behavior while making its eventual removal
        # restore the original type. Neutralization also covers incompatible layouts.
        _splice_extension_base(module, extension)
        for name, descriptor in extension.__dict__["_flextensor_slot_properties"].items():
            if extension.__dict__.get(name) is descriptor:
                delattr(extension, name)
        delattr(extension, "_flextensor_slot_properties")
        delattr(extension, "_flextensor_manager_ref")
        delattr(extension, "_flextensor_base_class")
    return module


def _walk_modules(model: Any) -> Iterator[torch.nn.Module]:
    """Yield ``model`` and every descendant module, for ``nn.Module`` and ``dict`` models."""
    if isinstance(model, dict):
        roots = [v for v in model.values() if isinstance(v, torch.nn.Module)]
    elif isinstance(model, torch.nn.Module):
        roots = [model]
    else:
        roots = []
    for root in roots:
        for module in root.modules():
            if is_torch_compiled_module(module):
                # Preserve Dynamo's exact-type checks; modules() still visits _orig_mod.
                continue
            yield module


def _restore_extension_state(
    previous_extensions: dict[type[torch.nn.Module], dict[str, Any]],
    previous_bases: dict[type, tuple[type, ...]],
) -> None:
    """Roll back descriptor neutralization and base splicing after a failed handoff."""
    for extension, previous_attributes in previous_extensions.items():
        for name in extension.__dict__.keys() - previous_attributes.keys():
            delattr(extension, name)
        for name, value in previous_attributes.items():
            if extension.__dict__.get(name) is not value:
                setattr(extension, name, value)
    for child, bases in reversed(previous_bases.items()):
        if child.__bases__ != bases:
            child.__bases__ = bases


def prepare_model(model: Any, tensor_manager: Any, *, in_place: bool = True) -> Any:
    """Recursively extend every module in ``model``, in place.

    ``in_place`` is accepted for compatibility; extension always happens in place.

    Every class changed by this call is restored if extension fails.
    """
    # Preserve previous generated classes as well as unextended classes.
    previous_classes: list[tuple[torch.nn.Module, type[torch.nn.Module]]] = []
    previous_extensions: dict[type[torch.nn.Module], dict[str, Any]] = {}
    previous_bases: dict[type, tuple[type, ...]] = {}
    try:
        for module in _walk_modules(model):
            previous_classes.append((module, type(module)))
            extension = _extension_class(module)
            if extension is not None and extension not in previous_extensions:
                previous_extensions[extension] = dict(extension.__dict__)
                previous_extensions[extension]["_flextensor_slot_properties"] = dict(
                    extension.__dict__["_flextensor_slot_properties"]
                )
            if extension is not None:
                for child in type(module).__mro__:
                    if extension in child.__bases__:
                        previous_bases.setdefault(child, child.__bases__)
            extend_nn_module(module, tensor_manager)
    except BaseException:
        _restore_extension_state(previous_extensions, previous_bases)
        for module, previous_class in reversed(previous_classes):
            if type(module) is not previous_class:
                module.__class__ = previous_class
        raise
    return model


def restore_model(model: Any) -> Any:
    """Undo :func:`prepare_model` for every module in ``model``, in place."""
    for module in _walk_modules(model):
        restore_nn_module(module)
    return model
