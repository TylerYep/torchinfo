from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn
from torch.jit import ScriptModule
from torch.nn.utils.parametrize import is_parametrized

from .enums import ColumnSettings

try:
    from torch.nn.parameter import is_lazy
except ImportError:

    def is_lazy(param: nn.Parameter) -> bool:  # type: ignore[misc]
        del param
        return False


DETECTED_INPUT_OUTPUT_TYPES = Sequence[Any] | Mapping[Any, torch.Tensor] | torch.Tensor


class _ParamSize(NamedTuple):
    numel: int
    trainable: int
    nbytes: int


class LayerInfo:
    """Class that holds information about a layer module."""

    def __init__(
        self,
        var_name: str,
        module: nn.Module,
        depth: int,
        parent_info: LayerInfo | None = None,
    ) -> None:
        # Identifying information
        self.layer_id = id(module)
        self.module = module
        self.class_name = (
            str(module.original_name)
            if isinstance(module, ScriptModule)
            else str(module._get_name())  # type: ignore[no-untyped-call]
        )
        # {layer name: {col_name: value_for_row}}
        self.inner_layers: dict[str, dict[ColumnSettings, Any]] = {}
        self.child_ids: dict[str, int] = {}
        self.depth = depth
        self.depth_index: int | None = None  # set at the very end
        self.children: list[LayerInfo] = []  # set at the very end
        self.executed = False
        self.parent_info = parent_info
        self.var_name = var_name
        self.is_leaf_layer = not any(self.module.children())
        # Parametrizing a layer (weight norm, spectral norm, ...) adds a child module
        # that computes its weights. The layer itself still does the work of a leaf.
        self.is_compute_layer = self.is_leaf_layer or (
            is_parametrized(module)
            and all(name == "parametrizations" for name, _ in module.named_children())
        )
        self.contains_lazy_param = False

        # Statistics
        self.is_recursive = False
        self.input_size: list[int] = []
        self.output_size: list[int] = []
        self.kernel_size = self.get_kernel_size(module)
        self.groups = self.get_groups(module)
        self.trainable_params = 0
        self.num_params = 0
        self.param_bytes = 0
        self._param_sizes: dict[int, _ParamSize] = {}
        self._shared_ids: set[int] = set()
        self.output_bytes = 0
        self.macs = 0

    def __repr__(self) -> str:
        return f"{self.class_name}: {self.depth}"

    @property
    def trainable(self) -> str:
        """
        Checks if the module is trainable. Returns:
            "True", if all the parameters are trainable (`requires_grad=True`)
            "False" if none of the parameters are trainable.
            "Partial" if some weights are trainable, but not all.
            "--" if no module has no parameters, like Dropout.
        """
        if self.num_params == 0:
            return "--"
        if self.trainable_params == 0:
            return "False"
        if self.num_params == self.trainable_params:
            return "True"
        if self.num_params > self.trainable_params:
            return "Partial"
        raise RuntimeError("Unreachable trainable calculation.")

    @staticmethod
    def calculate_size(
        inputs: DETECTED_INPUT_OUTPUT_TYPES | None, batch_dim: int | None
    ) -> tuple[list[int], int]:
        """
        Set input_size or output_size using the model's inputs.
        Returns the corrected shape of `inputs` and the size of
        a single element in bytes.
        """
        size: list[Any]
        if inputs is None:
            size, elem_bytes = [], 0

        # pack_padded_seq and pad_packed_seq store feature into data attribute
        elif (
            isinstance(inputs, (list, tuple))
            and inputs
            and hasattr(inputs[0], "data")
            and _has_callable_size(inputs[0].data)
        ):
            size, elem_bytes = _get_sized_object_size(inputs[0].data)
            if batch_dim is not None:
                size = [*size[:batch_dim], 1, *size[batch_dim + 1 :]]

        elif isinstance(inputs, Mapping):
            output = list(inputs.values())[-1]
            size, elem_bytes = nested_list_size(output)
            if batch_dim is not None:
                size = [[*size[:batch_dim], 1, *size[batch_dim + 1 :]]]

        elif isinstance(inputs, torch.Tensor):
            size = list(inputs.size())
            elem_bytes = inputs.element_size()

        elif isinstance(inputs, np.ndarray):  # type: ignore[unreachable]
            inputs_ = torch.from_numpy(inputs)  # type: ignore[unreachable]
            size, elem_bytes = list(inputs_.size()), inputs_.element_size()

        elif isinstance(inputs, (list, tuple)):
            size, elem_bytes = nested_list_size(inputs)
            if batch_dim is not None and batch_dim < len(size):
                size[batch_dim] = 1

        elif isinstance(inputs, torch.distributions.Distribution):
            size = list(inputs.batch_shape + inputs.event_shape)
            elem_bytes = 0

        elif hasattr(inputs, "data") and _has_callable_size(inputs.data):
            size, elem_bytes = _get_sized_object_size(inputs.data)
            if batch_dim is not None:
                size = [*size[:batch_dim], 1, *size[batch_dim + 1 :]]

        elif _has_callable_size(inputs):
            size, elem_bytes = _get_sized_object_size(inputs)

        else:
            raise TypeError(
                "Model contains a layer with an unsupported input or output type: "
                f"{inputs}, type: {type(inputs)}"
            )

        return size, elem_bytes

    @staticmethod
    def get_param_count(
        module: nn.Module, name: str, param: torch.Tensor
    ) -> tuple[int, str]:
        """
        Get count of number of params, accounting for mask.

        Masked models save parameters with the suffix "_orig" added.
        They have a buffer ending with "_mask" which has only 0s and 1s.
        If a mask exists, the sum of 1s in mask is number of params.
        """
        if name.endswith("_orig"):
            without_suffix = name[:-5]
            pruned_weights = rgetattr(module, f"{without_suffix}_mask")
            if pruned_weights is not None:
                parameter_count = int(torch.sum(pruned_weights))
                return parameter_count, without_suffix
        return param.nelement(), name

    @staticmethod
    def get_kernel_size(module: nn.Module) -> int | list[int] | None:
        if hasattr(module, "kernel_size"):
            k = module.kernel_size
            kernel_size: int | list[int]
            if isinstance(k, Iterable) and (
                not isinstance(k, torch.Tensor) or k.ndim > 0
            ):
                kernel_size = list(k)
            elif isinstance(k, (int, torch.Tensor)):
                kernel_size = int(k)
            else:
                raise TypeError(f"kernel_size has an unexpected type: {type(k)}")
            return kernel_size
        return None

    @staticmethod
    def get_groups(module: nn.Module) -> int | None:
        if hasattr(module, "groups"):
            return int(module.groups)  # type: ignore[arg-type]
        return None

    def get_layer_name(self, show_var_name: bool, show_depth: bool) -> str:
        layer_name = self.class_name
        if show_var_name and self.var_name:
            layer_name += f" ({self.var_name})"
        if show_depth and self.depth > 0:
            layer_name += f": {self.depth}"
            if self.depth_index is not None:
                layer_name += f"-{self.depth_index}"
        return layer_name

    def calculate_num_params(self) -> None:
        """
        Set num_params, trainable, inner_layers, and kernel_size
        using the module's parameters.
        """
        self.num_params = 0
        self.param_bytes = 0
        self.trainable_params = 0
        self._param_sizes.clear()
        self._shared_ids.clear()
        self.inner_layers = {}
        self.child_ids = {
            name: id(child) for name, child in self.module.named_children()
        }

        final_name = ""
        for name, param in self.module.named_parameters():
            if is_lazy(param):
                self.contains_lazy_param = True  # type: ignore[unreachable]
                continue
            cur_params, name = self.get_param_count(self.module, name, param)
            size = _ParamSize(
                cur_params,
                cur_params if param.requires_grad else 0,
                param.element_size() * cur_params,
            )
            self._param_sizes[id(param)] = size
            self.param_bytes += size.nbytes
            self.num_params += size.numel
            self.trainable_params += size.trainable

            # kernel_size for inner layer parameters
            ksize = list(param.size())
            # to make [in_shape, out_shape, ksize, ksize]
            if name == "weight" and len(ksize) > 1:
                ksize[0], ksize[1] = ksize[1], ksize[0]

            # RNN modules have inner weights such as weight_ih_l0
            # Don't show parameters for the overall model, show for individual layers
            if self.parent_info is not None or "." not in name:
                self.inner_layers[name] = {
                    ColumnSettings.KERNEL_SIZE: str(ksize),
                    ColumnSettings.NUM_PARAMS: f"├─{cur_params:,}",
                }
                final_name = name
        # Fix the final row to display more nicely
        if self.inner_layers:
            self.inner_layers[final_name][ColumnSettings.NUM_PARAMS] = (
                f"└─{self.inner_layers[final_name][ColumnSettings.NUM_PARAMS][2:]}"
            )

    def get_direct_param_ids(self) -> list[tuple[int, int, int, bool]]:
        """
        Return (param_tensor_id, num_params, param_bytes, is_trainable) for each
        parameter owned *directly* by this module (recurse=False), applying the
        same mask/lazy handling as calculate_num_params.
        """
        contributions = []
        for name, param in self.module.named_parameters(recurse=False):
            if is_lazy(param):
                continue  # type: ignore[unreachable]
            cur_params, _ = self.get_param_count(self.module, name, param)
            contributions.append(
                (
                    id(param),
                    cur_params,
                    param.element_size() * cur_params,
                    param.requires_grad,
                )
            )
        return contributions

    def get_weight_sizes(self, layers: Mapping[int, LayerInfo]) -> dict[str, int]:
        """
        Return the number of elements in each tensor that the forward pass uses.

        Weight norm, spectral norm and other parametrizations train tensors such as
        weight_g and weight_v, weight_orig or parametrizations.weight.original, and
        compute the weight from them. Those are replaced by the computed weight.

        layers maps module ids to the LayerInfo of every module executed so far.
        """
        sizes = {}
        for name, param in self.module.named_parameters():
            cur_params, name = self.get_param_count(self.module, name, param)
            if name.startswith("parametrizations.") and is_parametrized(self.module):
                name = name.split(".")[1]
                # Reading the attribute would run the parametrization again.
                parametrization = layers[id(self.module.parametrizations[name])]  # type: ignore[index]
                cur_params = (
                    prod(parametrization.output_size) if parametrization.executed else 0
                )
            elif name.endswith(("_g", "_v", "_orig")):
                computed_name = name.rpartition("_")[0]
                computed = getattr(self.module, computed_name, None)
                if isinstance(computed, torch.Tensor) and not isinstance(
                    computed, nn.Parameter
                ):
                    name, cur_params = computed_name, computed.nelement()
            sizes[name] = cur_params
        return sizes

    def calculate_macs(self, layers: Mapping[int, LayerInfo]) -> None:
        """
        Set MACs using the module's parameters and layer's output size, which is
        used for computing number of operations for Conv layers.

        Please note: Returned MACs is the number of MACs for the full tensor,
        i.e., taking the batch-dimension into account.
        """
        # Embedding lookups gather rows of the weight table; they perform no
        # multiply-adds, however large the vocabulary is.
        if isinstance(self.module, (nn.Embedding, nn.EmbeddingBag)) or (
            self.class_name in ("Embedding", "EmbeddingBag")
        ):
            return
        for name, cur_params in self.get_weight_sizes(layers).items():
            if name in ("weight", "bias"):
                # Prefer the actual Linear type before the name-based fallbacks.
                if isinstance(self.module, nn.Linear):
                    self.macs += int(cur_params * prod(self.output_size[:-1]))
                # ignore C when calculating Mult-Adds in ConvNd
                elif "ConvTranspose" in self.class_name and name == "weight":
                    # Each input element is multiplied with every kernel weight
                    # of its (in_channels, out_channels / groups) slice.
                    self.macs += int(
                        cur_params * prod(self.input_size[:1] + self.input_size[2:])
                    )
                elif "Conv" in self.class_name:
                    self.macs += int(
                        cur_params * prod(self.output_size[:1] + self.output_size[2:])
                    )
                elif "Linear" in self.class_name:
                    self.macs += int(cur_params * prod(self.output_size[:-1]))
                else:
                    self.macs += self.output_size[0] * cur_params
            # RNN modules have inner weights such as weight_ih_l0
            elif "weight" in name or "bias" in name:
                if isinstance(self.module, (nn.RNNBase, nn.RNNCellBase)):
                    # Each position before the feature dimension is one step:
                    # (L, N, H), (N, L, H), unbatched (L, H), packed
                    # (sum(lengths), H) or cell (N, H) outputs.
                    steps = prod(self.output_size[:-1])
                else:
                    steps = prod(self.output_size[:2])
                self.macs += steps * cur_params

    def check_recursive(self, layer_ids: set[int]) -> None:
        """
        If the current module is already-used, mark as (recursive).
        Must check before adding line to the summary.
        """
        if self.layer_id in layer_ids:
            self.is_recursive = True

    def macs_to_str(self, reached_max_depth: bool) -> str:
        """Convert MACs to string."""
        if self.macs <= 0:
            return "--"
        if self.is_compute_layer:
            return f"{self.macs:,}"
        if reached_max_depth:
            sum_child_macs = sum(
                child.macs for child in self.children if child.is_compute_layer
            )
            return f"{sum_child_macs:,}"
        return "--"

    def num_params_to_str(self, reached_max_depth: bool) -> str:
        """Convert num_params to string."""
        if self.num_params == 0:
            return "--"
        if self.is_recursive:
            return "(recursive)"
        if reached_max_depth or self.is_leaf_layer:
            params = self._row_size(reached_max_depth)
            count = f"{params.numel:,}"
            return count if params.trainable else f"({count})"
        leftover_params = self.leftover_params()
        return f"{leftover_params:,}" if leftover_params > 0 else "--"

    def params_percent(
        self, total_params: int, reached_max_depth: bool, precision: int = 2
    ) -> str:
        """Convert num_params to string."""
        spacing = 5
        zero = f"{' ' * spacing}--"
        if total_params == 0:
            return zero
        if self.is_recursive:
            return "(recursive)"
        params = self._row_size(reached_max_depth).numel
        if params == 0:
            return zero
        return f"{params / total_params:>{precision + spacing}.{precision}%}"

    def _child_param_ids(self) -> set[int]:
        return {
            param_id
            for child in self.children
            if child.depth == self.depth + 1
            for param_id in child._param_sizes
        }

    def account_for_shared_params(self, seen: set[int]) -> None:
        """Credit a tied tensor to its first row, including when rows are collapsed."""
        if self.is_recursive:
            return
        ids = self._param_sizes.keys()
        self._shared_ids = ids & seen
        if self.num_params and ids <= seen:
            self.is_recursive = True
            return
        # Children will claim their parameters when we visit their rows. Leave
        # parameters of unexecuted children on the nearest visible ancestor.
        seen.update(ids - self._child_param_ids())

    def _row_size(self, reached_max_depth: bool) -> _ParamSize:
        """Exclude parameters credited to earlier rows or visible children."""
        if (reached_max_depth or self.is_leaf_layer) and not self._shared_ids:
            return _ParamSize(self.num_params, self.trainable_params, self.param_bytes)
        ids = self._param_sizes.keys() - self._shared_ids
        if not reached_max_depth:
            ids.difference_update(self._child_param_ids())
        return _ParamSize(
            sum(self._param_sizes[i].numel for i in ids),
            sum(self._param_sizes[i].trainable for i in ids),
            sum(self._param_sizes[i].nbytes for i in ids),
        )

    def leftover_params(self) -> int:
        return self._row_size(reached_max_depth=False).numel

    def leftover_trainable_params(self) -> int:
        return self._row_size(reached_max_depth=False).trainable

    def leftover_param_bytes(self) -> int:
        return self._row_size(reached_max_depth=False).nbytes


def _has_callable_size(obj: Any) -> bool:
    return hasattr(obj, "size") and callable(obj.size)


def _get_sized_object_size(obj: Any) -> tuple[list[int], int]:
    """Return (shape, element_size) for an object with a callable size() method."""
    elem_bytes = (
        int(obj.element_size())
        if hasattr(obj, "element_size") and callable(obj.element_size)
        else 0
    )
    return [int(dim) for dim in obj.size()], elem_bytes


def nested_list_size(inputs: DETECTED_INPUT_OUTPUT_TYPES) -> tuple[list[int], int]:
    """Flattens nested list size."""
    if hasattr(inputs, "tensors"):
        size, elem_bytes = nested_list_size(inputs.tensors)
    elif isinstance(inputs, torch.Tensor):
        size, elem_bytes = list(inputs.size()), inputs.element_size()
    elif isinstance(inputs, np.ndarray):
        # preserves dtype
        inputs_torch = torch.from_numpy(inputs)
        size, elem_bytes = list(inputs_torch.size()), inputs_torch.element_size()
    elif isinstance(inputs, Mapping):
        size, elem_bytes = nested_list_size(list(inputs.values()))
    elif _has_callable_size(inputs):
        size, elem_bytes = _get_sized_object_size(inputs)
    elif not hasattr(inputs, "__getitem__") or not inputs:
        size, elem_bytes = [], 0
    elif isinstance(inputs, (list, tuple)):
        size, elem_bytes = nested_list_size(inputs[0])
    else:
        size, elem_bytes = [], 0

    return size, elem_bytes


def prod(num_list: Iterable[int] | torch.Size) -> int:
    result = 1
    if isinstance(num_list, Iterable):
        for item in num_list:
            result *= prod(item) if isinstance(item, Iterable) else item
    return result


def rgetattr(module: nn.Module, attr: str) -> torch.Tensor | None:
    """Get the tensor submodule called attr from module."""
    for attr_i in attr.split("."):
        if not hasattr(module, attr_i):
            return None
        module = getattr(module, attr_i)
    assert isinstance(module, torch.Tensor)  # type: ignore[unreachable]
    return module  # type: ignore[unreachable]


def get_children_layers(summary_list: list[LayerInfo], index: int) -> list[LayerInfo]:
    """Fetches all of the children of a given layer."""
    num_children = 0
    for layer in summary_list[index + 1 :]:
        if layer.depth <= summary_list[index].depth:
            break
        num_children += 1
    return summary_list[index + 1 : index + 1 + num_children]
