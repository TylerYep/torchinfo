import copy
import sys
from collections.abc import Callable
from typing import Any

import pytest
import torch
from torch import nn
from torch.nn.utils import parametrizations, prune, spectral_norm, weight_norm
from torch.nn.utils.parametrize import register_parametrization
from torch.nn.utils.rnn import pack_padded_sequence

from tests.conftest import verify_output_str
from tests.fixtures.models import (
    AutoEncoder,
    CategoricalOutputModel,
    CNNModuleList,
    ContainerModule,
    ConvLayerA,
    ConvLayerB,
    CustomParameter,
    DictParameter,
    DictWithNonTensorValues,
    EdgecaseInputOutputModel,
    EmptyModule,
    FakePrunedLayerModel,
    HighlyNestedDictModel,
    InsideModel,
    LinearModel,
    LSTMNet,
    MixedTrainable,
    MixedTrainableParameters,
    MixedTrainingModel,
    ModuleDictModel,
    MultipleInputNetDifferentDtypes,
    NamedTuple,
    NormalOutputModel,
    PackPaddedLSTM,
    ParameterFCNet,
    ParameterListModel,
    PartialJITModel,
    PrunedLayerNameModel,
    RecursiveNet,
    RecursiveWithMissingLayers,
    RegisterParameter,
    ReturnDict,
    ReuseLinear,
    ReuseLinearExtended,
    ReuseReLU,
    ScalarTensorInputNet,
    SharedModuleInNestedList,
    SiameseNets,
    SimpleRNN,
    SingleInputNet,
    TensorKernelSizeConv,
    TiedWeightsModel,
    UninitializedParameterModel,
)
from torchinfo import ColumnSettings, summary
from torchinfo.enums import Units, Verbosity


def test_basic_summary() -> None:
    model = SingleInputNet()

    summary(model)


def test_string_result() -> None:
    results = summary(SingleInputNet(), input_size=(16, 1, 28, 28))
    result_str = f"{results}\n"

    verify_output_str(result_str, "tests/test_output/string_result.out")


def test_single_input() -> None:
    model = SingleInputNet()

    # input_size keyword arg intentionally omitted.
    results = summary(model, (2, 1, 28, 28))

    assert len(results.summary_list) == 6, "Should find 6 layers"
    assert results.total_params == 21840
    assert results.trainable_params == 21840


def test_input_tensor() -> None:
    metrics = summary(SingleInputNet(), input_data=torch.randn(5, 1, 28, 28))

    assert metrics.input_size == torch.Size([5, 1, 28, 28])


def test_batch_size_optimization() -> None:
    model = SingleInputNet()

    # batch size intentionally omitted.
    results = summary(model, (1, 28, 28), batch_dim=0)

    assert len(results.summary_list) == 6, "Should find 6 layers"
    assert results.total_params == 21840
    assert results.trainable_params == 21840


def test_single_linear_layer() -> None:
    model = torch.nn.Linear(2, 5)

    results = summary(model)
    results = summary(model, input_size=(1, 2))

    assert results.total_params == 15
    assert results.trainable_params == 15


def test_training_mode() -> None:
    summary(torch.nn.Linear(2, 5), input_data=torch.zeros(1, 2), mode="train")


@pytest.mark.parametrize("training", [True, False])
@pytest.mark.parametrize("mode", ["same", "train", "eval"])
@pytest.mark.parametrize("fail", [True, False])
def test_preserve_module_training_modes(
    training: bool, mode: str, *, fail: bool
) -> None:
    model = MixedTrainingModel(training=training, fail=fail)
    before = [module.training for module in model.modules()]
    if fail:
        with pytest.raises(RuntimeError, match="Failed to run torchinfo") as caught:
            summary(model, input_data=torch.zeros(2, 3), mode=mode, verbose=0)
        assert isinstance(caught.value.__cause__, ValueError)
    else:
        summary(model, input_data=torch.zeros(2, 3), mode=mode, verbose=0)
    expected = before if mode == "same" else [mode == "train"] * len(before)
    assert model.observed_modes == expected
    assert [module.training for module in model.modules()] == before
    assert all(not module._forward_hooks for module in model.modules())
    assert all(not module._forward_pre_hooks for module in model.modules())


def test_preserve_shared_module_training_modes() -> None:
    shared = nn.Linear(3, 3)
    model = nn.Sequential(nn.Sequential(shared), nn.Sequential(shared))
    model.train()
    model[0].eval()
    model[1].train()
    before = [module.training for module in model.modules()]
    summary(model, input_data=torch.zeros(2, 3), mode="eval", verbose=0)
    assert [module.training for module in model.modules()] == before


def test_uninitialized_tensor() -> None:
    model = UninitializedParameterModel()
    summary(model)
    summary(model, input_data=torch.randn(2, 2))


def test_multiple_input_types() -> None:
    model = MultipleInputNetDifferentDtypes()
    input_size = (1, 300)
    if torch.cuda.is_available():
        dtypes = [
            torch.cuda.FloatTensor,  # type: ignore[attr-defined]
            torch.cuda.LongTensor,  # type: ignore[attr-defined]
        ]
    else:
        dtypes = [torch.FloatTensor, torch.LongTensor]

    results = summary(model, input_size=[input_size, input_size], dtypes=dtypes)

    assert results.total_params == 31120
    assert results.trainable_params == 31120


def test_single_input_all_cols() -> None:
    model = SingleInputNet()
    input_shape = (7, 1, 28, 28)
    summary(
        model,
        input_data=torch.randn(*input_shape),
        depth=1,
        col_names=list(ColumnSettings),
        col_width=20,
    )


def test_groups() -> None:
    input_shape = (7, 16, 28, 28)
    module = nn.Conv2d(16, 32, 3, groups=4)
    col_names = ("kernel_size", "groups", "input_size", "output_size", "num_params", "mult_adds")
    summary(
        module,
        input_data=torch.randn(*input_shape),
        depth=1,
        col_names=col_names,
        col_width=20,
    )


def test_linear() -> None:
    input_shape = (32, 16, 8)
    module = nn.Linear(8, 64)
    col_names = ("input_size", "output_size", "num_params", "mult_adds")
    input_data = torch.randn(*input_shape)
    summary(
        module,
        input_data=input_data,
        depth=1,
        col_names=col_names,
        col_width=20,
    )


def test_single_input_batch_dim() -> None:
    model = SingleInputNet()
    col_names = ("kernel_size", "input_size", "output_size", "num_params", "mult_adds")
    summary(
        model,
        input_size=(1, 28, 28),
        depth=1,
        col_names=col_names,
        col_width=20,
        batch_dim=0,
    )


def test_pruning() -> None:
    model = SingleInputNet()
    for module in model.modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            prune.l1_unstructured(  # type: ignore[no-untyped-call]
                module, "weight", 0.5
            )
    results = summary(model, input_size=(16, 1, 28, 28))

    assert results.total_params == 10965
    assert results.total_mult_adds == 3957600


def test_dict_input() -> None:
    # TODO: expand this test to handle intermediate dict layers.
    model = MultipleInputNetDifferentDtypes()
    input_data = torch.randn(1, 300)
    other_input_data = torch.randn(1, 300).long()

    summary(model, input_data={"x1": input_data, "x2": other_input_data})


def test_row_settings() -> None:
    model = SingleInputNet()

    summary(model, input_size=(16, 1, 28, 28), row_settings=("var_names",))


def test_formatting_options() -> None:
    model = SingleInputNet()

    results = summary(model, input_size=(16, 1, 28, 28), verbose=0)
    results.formatting.macs_units = Units.NONE
    print(results)

    results.formatting.params_size_units = Units.TERABYTES
    results.formatting.macs_units = Units.TERABYTES
    print(results)

    results.formatting.params_size_units = Units.KILOBYTES
    results.formatting.params_count_units = Units.NONE
    results.formatting.macs_units = Units.TERABYTES
    print(results)


def test_jit() -> None:
    model = LinearModel()
    model_jit = torch.jit.script(model)
    x = torch.randn(64, 128)

    regular_model = summary(model, input_data=x)
    jit_model = summary(model_jit, input_data=x)

    assert len(regular_model.summary_list) == len(jit_model.summary_list)


def test_partial_jit() -> None:
    model_jit = torch.jit.script(PartialJITModel())

    summary(model_jit, input_data=torch.randn(2, 1, 28, 28))


def test_custom_parameter() -> None:
    model = CustomParameter(8, 4)

    summary(model, input_size=(1,))


def test_parameter_list() -> None:
    model = ParameterListModel()

    summary(
        model,
        input_size=(100, 100),
        verbose=2,
        col_names=list(ColumnSettings),
        col_width=20,
    )


def test_dict_parameters_1() -> None:
    model = DictParameter()

    input_data = {256: torch.randn(10, 1), 512: [torch.randn(10, 1)]}
    summary(model, input_data={"x": input_data, "scale_factor": 5})


def test_dict_parameters_2() -> None:
    model = DictParameter()

    input_data = {256: torch.randn(10, 1), 512: [torch.randn(10, 1)]}
    summary(model, input_data={"x": input_data}, scale_factor=5)


def test_dict_parameters_3() -> None:
    model = DictParameter()

    input_data = {256: torch.randn(10, 1), 512: [torch.randn(10, 1)]}
    summary(model, input_data=[input_data], scale_factor=5)


def test_dict_with_string_value() -> None:
    # Regression test for issue #268: string values in input dict caused TypeError
    model = DictWithNonTensorValues()
    summary(model, input_data=[{"tensor": torch.rand(1, 3, 32, 32), "label": "cat"}])


def test_dict_with_none_value() -> None:
    # Regression test for issue #268: None values in input dict caused TypeError
    model = DictWithNonTensorValues()
    summary(model, input_data=[{"tensor": torch.rand(1, 3, 32, 32), "mask": None}])


def test_lstm() -> None:
    # results = summary(LSTMNet(), input_size=(100, 1), dtypes=[torch.long])
    results = summary(
        LSTMNet(),
        input_size=(1, 100),
        dtypes=[torch.long],
        verbose=Verbosity.VERBOSE,
        col_width=20,
        col_names=("kernel_size", "output_size", "num_params", "mult_adds"),
        row_settings=("var_names",),
    )

    assert len(results.summary_list) == 4, "Should find 4 layers"


def test_lstm_custom_batch_size() -> None:
    # batch_size intentionally omitted.
    results = summary(LSTMNet(), (100,), dtypes=[torch.long], batch_dim=1)

    assert len(results.summary_list) == 4, "Should find 4 layers"


def test_recursive() -> None:
    results = summary(RecursiveNet(), input_size=(1, 64, 28, 28))
    second_layer = results.summary_list[2]

    assert len(results.summary_list) == 7, "Should find 7 layers"
    assert (
        second_layer.num_params_to_str(reached_max_depth=False) == "(recursive)"
    ), "should not count the second layer again"
    assert results.total_params == 36928
    assert results.trainable_params == 36928
    assert results.total_mult_adds == 173709312


def test_siamese_net() -> None:
    metrics = summary(SiameseNets(), input_size=[(1, 1, 88, 88), (1, 1, 88, 88)])

    assert round(metrics.float_to_megabytes(metrics.total_input), 2) == 0.25


def test_container() -> None:
    summary(ContainerModule(), input_size=(1, 5), depth=4)
    summary(ContainerModule(), input_size=(5,))


def test_empty_module() -> None:
    summary(EmptyModule())


def test_device() -> None:
    model = SingleInputNet()
    # input_size
    summary(model, input_size=(5, 1, 28, 28), device="cpu")  # type: ignore[arg-type]

    # input_data
    input_data = torch.randn(5, 1, 28, 28)
    summary(model, input_data=input_data)
    summary(model, input_data=input_data, device="cpu")  # type: ignore[arg-type]
    summary(model, input_data=input_data.to("cpu"))
    summary(model, input_data=input_data.to("cpu"), device=torch.device("cpu"))


def test_pack_padded() -> None:
    # use explicit device=cpu
    # see: https://github.com/pytorch/pytorch/issues/43227
    device = torch.device("cpu")

    x = torch.ones([20, 128]).long().to(device)
    # fmt: off

    y = torch.Tensor([
        13, 12, 11, 11, 11, 11, 11, 11, 11, 11, 10, 10, 10, 10, 10,
        10, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 9, 9, 9, 9, 9, 9,
        9, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8, 8, 8, 8, 7, 7, 7, 7, 7,
        7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6,
        6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6, 6,
        6, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5,
        5, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4
    ]).long().to(device)
    # fmt: on

    summary(PackPaddedLSTM(), input_data=x, lengths=y, device=device)


def test_module_dict() -> None:
    summary(
        ModuleDictModel(),
        input_data=torch.randn(1, 10, 3, 3),
        layer_type="conv",
        activation_type="lrelu",
    )
    summary(
        ModuleDictModel(),
        input_data=torch.randn(1, 10, 3, 3),
        layer_type="pool",
        activation_type="prelu",
    )


def test_highly_nested_dict_model() -> None:
    """
    Test the following three if-clauses
    from LayerInfo.calculate_size.extract_tensor: 1, 2, 4, 5
    (starts counting from 1)
    """
    model = HighlyNestedDictModel()
    summary(model, input_data=torch.ones(10))


def test_edgecase_input_output_model() -> None:
    """
    Test the following two if-clauses
    from LayerInfo.calculate_size.extract_tensor: 3
    (starts counting from 1) as well as the final return.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EdgecaseInputOutputModel().to(device)
    summary(model, input_data=[{}])


def test_model_with_args() -> None:
    summary(RecursiveNet(), input_size=(1, 64, 28, 28), args1="args1", args2="args2")


def test_input_size_possibilities() -> None:
    test = CustomParameter(2, 3)

    summary(test, input_size=[(2,)])
    summary(test, input_size=((2,),))
    summary(test, input_size=(2,))
    summary(test, input_size=[2])


def test_multiple_input_sizes_tuple_of_lists() -> None:
    model = MultipleInputNetDifferentDtypes()

    results = summary(model, input_size=([1, 300], [1, 300]), verbose=0)

    assert results.input_size == [[1, 300], [1, 300]]
    assert results.total_params == 31120


def test_multiple_input_tensor_args() -> None:
    input_data = torch.randn(1, 300)
    other_input_data = torch.randn(1, 300).long()

    metrics = summary(
        MultipleInputNetDifferentDtypes(), input_data=input_data, x2=other_input_data
    )

    assert metrics.input_size == torch.Size([1, 300])


def test_multiple_input_tensor_dict() -> None:
    input_data = torch.randn(1, 300)
    other_input_data = torch.randn(1, 300).long()

    metrics = summary(
        MultipleInputNetDifferentDtypes(),
        input_data={"x1": input_data, "x2": other_input_data},
    )

    assert metrics.input_size == {
        "x1": torch.Size([1, 300]),
        "x2": torch.Size([1, 300]),
    }


def test_multiple_input_tensor_list() -> None:
    input_data = torch.randn(1, 300)
    other_input_data = torch.randn(1, 300).long()

    metrics = summary(
        MultipleInputNetDifferentDtypes(), input_data=[input_data, other_input_data]
    )

    assert metrics.input_size == [torch.Size([1, 300]), torch.Size([1, 300])]


@pytest.mark.parametrize("coalesced", [False, True])
def test_sparse_input(coalesced: bool) -> None:
    # https://github.com/TylerYep/torchinfo/issues/150
    class GraphConvolution(nn.Module):
        def __init__(self, in_features: int, out_features: int) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.randn(in_features, out_features))

        def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
            return torch.spmm(adj, x @ self.weight)

    class GCN(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gc1 = GraphConvolution(16, 8)
            self.gc2 = GraphConvolution(8, 4)

        def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.gc2(torch.relu(self.gc1(x, adj)), adj)
            return out

    features = torch.randn(10, 16)
    adj = torch.sparse_coo_tensor(
        torch.tensor([[0, 1, 2, 0], [1, 2, 0, 1]]), torch.ones(4), (10, 10)
    )
    if coalesced:
        adj = adj.coalesce()
    expected_input_memory = sum(
        sys.getsizeof(tensor.untyped_storage())
        for tensor in (features, adj._indices(), adj._values())
    )

    metrics = summary(GCN(), input_data=[features, adj], verbose=0)

    assert metrics.total_params == 16 * 8 + 8 * 4 == 160
    assert metrics.trainable_params == 160
    assert metrics.total_input == expected_input_memory
    assert adj.is_coalesced() is coalesced


def test_namedtuple() -> None:
    model = NamedTuple()
    input_size = [(2, 1, 28, 28), (2, 1, 28, 28)]
    named_tuple = model.Point(*input_size)

    # explicitly use cpu to prevent mixed device
    # when cuda is available
    summary(model, input_size=input_size, z=named_tuple, device=torch.device("cpu"))


def test_return_dict() -> None:
    input_size = [torch.Size([1, 28, 28]), [12]]

    metrics = summary(ReturnDict(), input_size=input_size, col_width=65, batch_dim=0)

    assert metrics.input_size == [(1, 28, 28), [12]]


def test_autoencoder() -> None:
    model = AutoEncoder()
    summary(
        model,
        input_size=(1, 3, 64, 64),
        col_names=(
            ColumnSettings.OUTPUT_SIZE,
            ColumnSettings.NUM_PARAMS,
            ColumnSettings.KERNEL_SIZE,
        ),
    )


def test_reusing_activation_layers() -> None:
    act = nn.LeakyReLU(inplace=True)
    model1 = nn.Sequential(act, nn.Identity(), act, nn.Identity(), act)
    model2 = nn.Sequential(
        nn.LeakyReLU(inplace=True),
        nn.Identity(),
        nn.LeakyReLU(inplace=True),
        nn.Identity(),
        nn.LeakyReLU(inplace=True),
    )

    result_1 = summary(model1)
    result_2 = summary(model2)

    assert len(result_1.summary_list) == len(result_2.summary_list) == 6


def test_mixed_trainable_parameters() -> None:
    result = summary(MixedTrainableParameters(), verbose=Verbosity.VERBOSE)

    assert result.trainable_params == 10
    assert result.total_params == 20


def test_too_many_linear() -> None:
    net = ReuseLinear()
    summary(net, (2, 10))


def test_too_many_linear_plus_existing_hooks() -> None:
    a, b = False, False

    def pre_hook(module: nn.Module, inputs: Any) -> None:
        del module, inputs
        nonlocal a
        a = True

    def hook(module: nn.Module, inputs: Any, outputs: Any) -> None:
        del module, inputs, outputs
        nonlocal b
        b = True

    net = ReuseLinearExtended()
    result_1 = summary(net, (2, 10))

    net = ReuseLinearExtended()
    net.linear.register_forward_pre_hook(pre_hook)
    net.linear.register_forward_hook(hook)

    result_2 = summary(net, (2, 10))

    assert a is True
    assert b is True
    assert str(result_1) == str(result_2)


def test_too_many_relus() -> None:
    summary(ReuseReLU(), (4, 4, 64, 64))


def test_pruned_adversary() -> None:
    model = PrunedLayerNameModel(8, 4)

    results = summary(model, input_size=(1,))

    assert results.total_params == 32

    second_model = FakePrunedLayerModel(8, 4)

    results = summary(second_model, input_size=(1,))

    assert results.total_params == 32  # should be 64


def test_trainable_column() -> None:
    summary(
        MixedTrainable(),
        input_size=(1, 1, 1),
        col_names=("kernel_size", "input_size", "output_size", "trainable"),
    )


def test_empty_module_list() -> None:
    summary(nn.ModuleList())


def test_single_parameter_model() -> None:
    class ParameterA(nn.Module):
        """A model with one parameter."""

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1024))

    class ParameterB(nn.Module):
        """A model with one parameter and one Conv2d layer."""

        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.zeros(1024))
            self.conv = nn.Conv2d(3, 6, 3)

    summary(ParameterA())
    summary(ParameterB())
    summary(ParameterA(), verbose=2)
    summary(ParameterB(), verbose=2)


def test_register_parameter() -> None:
    model = RegisterParameter(nn.Linear(2, 2), nn.Linear(2, 2))
    result = summary(model)
    expected = sum(w.numel() for w in model.parameters() if w.requires_grad)
    assert result.total_params == expected == 14


def test_parameters_with_other_layers() -> None:
    input_data = torch.randn(3, 128)
    summary(ParameterFCNet(128, 64, 32), input_data=input_data, verbose=2)
    summary(ParameterFCNet(128, 64), input_data=input_data, verbose=2)


def test_nested_leftover_params() -> None:
    x = torch.zeros(100, 2)
    result = summary(InsideModel(), input_data=[x], row_settings=("var_names",))
    expected = sum(p.numel() for p in InsideModel().parameters() if p.requires_grad)
    assert result.total_params == expected == 8
    # param_bytes must also include params held directly by non-leaf modules
    # (param_0 on InsideModel, param_1 on Inside), not just leaf layers.
    expected_bytes = sum(
        p.numel() * p.element_size() for p in InsideModel().parameters()
    )
    assert result.total_param_bytes == expected_bytes == 32


def test_recursive_with_missing_layers() -> None:
    summary(
        RecursiveWithMissingLayers(),
        input_data=[torch.rand((2, 3, 128, 128))],
        row_settings=("depth", "var_names"),
    )


def test_cnn_module_list() -> None:
    summary(CNNModuleList(ConvLayerA), input_size=[1, 1, 10])
    summary(CNNModuleList(ConvLayerB), input_size=[1, 1, 10])


def test_shared_module_in_nested_list() -> None:
    # Regression test for #327: a module instance shared across several parents
    # (here one ReLU reused by every block) combined with nested ModuleLists
    # previously corrupted the hierarchy and double-counted parameters.
    model = SharedModuleInNestedList()
    # depth=4 so the shared Linear leaves are shown and the Param# column is
    # visibly accounted for (each counted once, not once per parent).
    result = summary(model, input_size=(1, 4), depth=4)

    # 3 blocks * 2 Linear(4, 4) = 6 layers, each 4*4 + 4 = 20 params -> 120 total
    expected = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert result.total_params == expected == 120
    assert result.trainable_params == 120


def test_tied_weights() -> None:
    # Regression test for #322/#377: a single parameter tensor shared across two
    # distinct modules (weight tying) was counted once per module, overestimating
    # the total. It must be counted once, matching model.parameters().
    model = TiedWeightsModel()
    result = summary(
        model, input_data=torch.randint(0, 1000, (2, 8)), depth=2, verbose=0
    )

    expected = sum(p.numel() for p in model.parameters())
    assert expected == 64_000  # tied weight counted once, not 128_000
    assert result.total_params == expected
    assert result.trainable_params == expected
    root, embedding, head = result.summary_list
    assert root.leftover_params() == 0
    assert embedding.num_params_to_str(False) == "64,000"
    assert head.num_params_to_str(False) == "(recursive)"


def test_partially_tied_weights() -> None:
    first, second = nn.Linear(3, 3), nn.Linear(3, 3)
    second.weight = first.weight
    model = nn.Sequential(first, second)
    result = summary(
        model,
        input_data=torch.ones(2, 3),
        col_names=("num_params", "params_percent"),
        verbose=0,
    )
    root, left, right = result.summary_list

    # Both layers use the weight, but only the second bias adds new parameters.
    assert result.total_params == 15
    assert result.total_mult_adds == 48
    assert left.num_params == right.num_params == 12
    assert root.leftover_params() == 0
    assert root.leftover_trainable_params() == 0
    assert root.leftover_param_bytes() == 0
    assert left.num_params_to_str(False) == "12"
    assert right.num_params_to_str(False) == "3"
    assert left.params_percent(result.total_params, False).strip() == "80.00%"
    assert right.params_percent(result.total_params, False).strip() == "20.00%"
    assert root.params_percent(result.total_params, False).strip() == "--"


def test_partially_tied_weights_at_depth_limit() -> None:
    first, second = nn.Linear(3, 3), nn.Linear(3, 3)
    second.weight = first.weight
    assert second.bias is not None
    second.bias.requires_grad_(False)
    model = nn.Sequential(nn.Sequential(first), nn.Sequential(second))
    result = summary(model, depth=1, verbose=0)
    root, left, _, right, _ = result.summary_list

    assert result.total_params == 15
    assert result.trainable_params == 12
    assert root.num_params_to_str(True) == "15"
    assert left.num_params_to_str(True) == "12"
    assert right.num_params_to_str(True) == "(3)"
    assert right.params_percent(result.total_params, True).strip() == "20.00%"


def test_verbose_nested_parameter_rows() -> None:
    block = ParameterFCNet(2, 2, 2)
    model = nn.Sequential(block)
    inputs = torch.ones(1, 2)

    expanded = summary(model, input_data=inputs, depth=2, verbose=2)
    summary(model, input_data=inputs, depth=1, verbose=2)

    block.add_module("fc2", nn.Identity())
    print(expanded)


def test_verbose_unexecuted_child_parameters() -> None:
    block = ParameterFCNet(2, 2)
    block.fc2 = nn.Linear(2, 2)
    summary(nn.Sequential(block), input_data=torch.ones(1, 2), depth=2, verbose=2)


def test_hide_recursive_layers() -> None:
    model = SimpleRNN()
    summary(model, input_size=(2, 3))
    summary(model, input_size=(2, 3), row_settings=("depth", "hide_recursive_layers"))


def test_hide_recursive_layers_outside_loop() -> None:
    model = SimpleRNN(repeat_outside_loop=True)
    summary(model, input_size=(2, 3))
    summary(model, input_size=(2, 3), row_settings=("depth", "hide_recursive_layers"))


def test_tensor_kernel_size() -> None:
    # Regression test for #355/#365: modules that store kernel_size as a 0-d
    # torch.Tensor (e.g. HuggingFace EncodecConv1d / MimiConv1d) previously
    # raised TypeError: iteration over a 0-d tensor.
    summary(TensorKernelSizeConv(), input_size=(1, 1, 16))


def test_scalar_tensor_input_size() -> None:
    # Regression test for #311: passing [] as a size for a 0-d scalar tensor
    # via input_size previously raised TypeError because torch.rand(*[]) expands
    # to torch.rand() with no arguments, which PyTorch rejects.
    model = ScalarTensorInputNet()

    # Way 1: [] in input_size denotes a 0-d scalar tensor.
    metrics = summary(model, input_size=[[1, 10], []], dtypes=[torch.float32, torch.float32])
    assert metrics.total_params == 55  # Linear(10, 5): weight=50, bias=5

    # Way 2: passing an actual 0-d tensor via input_data should also work.
    x = torch.rand([1, 10])
    t = torch.rand([])
    metrics2 = summary(model, input_data=[x, t])
    assert metrics2.total_params == 55


def test_categorical_distribution_output() -> None:
    # Regression test for #329: models returning a torch.distributions.Categorical
    # previously raised TypeError in calculate_size.
    model = CategoricalOutputModel(input_dim=10, output_dim=5)
    metrics = summary(model, input_size=(1, 10))

    # batch_shape=(1,), event_shape=() → output size [1]
    assert metrics.total_params == 55  # Linear(10, 5): weight=50, bias=5
    assert model(torch.rand(1, 10)).batch_shape == torch.Size([1])


def test_normal_distribution_output() -> None:
    # Distributions other than Categorical should also work (generalisation of #329 fix).
    model = NormalOutputModel(input_dim=10, output_dim=5)
    metrics = summary(model, input_size=(1, 10))

    # batch_shape=(1, 5), event_shape=() → output size [1, 5]
    assert metrics.total_params == 110  # two Linear(10, 5) layers: 2 * 55


def test_missing_element_size() -> None:
    # Regression test for #204: custom tensor objects with size() but no
    # element_size() should report their shape with 0 element bytes instead of
    # raising AttributeError or TypeError.
    class SizedOnlyTensor:
        def __init__(self, shape: torch.Size) -> None:
            self._shape = shape

        def size(self) -> torch.Size:
            return self._shape

    class IndexableSizedOnlyTensor(SizedOnlyTensor):
        def __getitem__(self, idx: int) -> Any:
            return self

    class SizedWithBytesTensor(SizedOnlyTensor):
        def element_size(self) -> int:
            return 4

    class SizedDataWrapper:
        def __init__(self, shape: torch.Size) -> None:
            self.data = SizedOnlyTensor(shape)

    class LiftLayer(nn.Module):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.mode = mode

        def forward(self, x: torch.Tensor) -> Any:
            if self.mode == "wrap_data":
                return SizedDataWrapper(x.size())
            if self.mode == "indexable":
                return IndexableSizedOnlyTensor(x.size())
            if self.mode == "with_bytes":
                return SizedWithBytesTensor(x.size())
            if self.mode == "tuple":
                return (SizedOnlyTensor(x.size()),)
            return SizedOnlyTensor(x.size())

    class ConsumeLayer(nn.Module):
        def forward(self, x: Any) -> torch.Tensor:
            if isinstance(x, tuple):
                x = x[0]
            shape = x.data.size() if hasattr(x, "data") else x.size()
            return torch.zeros(shape)

    class CustomTensorModel(nn.Module):
        def __init__(self, mode: str) -> None:
            super().__init__()
            self.lift = LiftLayer(mode)
            self.consume = ConsumeLayer()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out: torch.Tensor = self.consume(self.lift(x))
            return out

    for mode in ("direct", "wrap_data", "indexable", "tuple"):
        result = summary(CustomTensorModel(mode), input_size=(2, 3, 4), verbose=0)
        assert result.summary_list[1].output_size == [2, 3, 4]
        assert result.summary_list[1].output_bytes == 0
        assert result.summary_list[2].input_size == [2, 3, 4]

    bytes_result = summary(
        CustomTensorModel("with_bytes"), input_size=(2, 3, 4), verbose=0
    )
    assert bytes_result.summary_list[1].output_size == [2, 3, 4]
    assert bytes_result.summary_list[1].output_bytes == 2 * 3 * 4 * 4
    assert bytes_result.summary_list[2].input_size == [2, 3, 4]


def test_conv_transpose_mult_adds() -> None:
    # Transposed convolutions multiply every input element with the kernel, so
    # weight mult-adds scale with the input size and bias mult-adds with the output.
    conv1d = nn.ConvTranspose1d(4, 6, 3, stride=2, groups=2, bias=False)
    metrics = summary(conv1d, input_size=(2, 4, 10), verbose=0)
    assert metrics.total_mult_adds == 36 * 2 * 10

    conv2d = nn.ConvTranspose2d(4, 6, 3, stride=2, groups=2)
    metrics = summary(conv2d, input_size=(2, 4, 9, 9), verbose=0)
    weight_macs = 108 * 2 * 9 * 9
    bias_macs = 6 * 2 * 19 * 19
    assert metrics.total_mult_adds == weight_macs + bias_macs


def test_embedding_mult_adds() -> None:
    # An embedding lookup gathers rows of the weight table, so it performs no
    # multiply-adds however large the vocabulary is. Only the Linear counts:
    # weight (4096 * 10) and bias (10) for each of the 2 batch elements.
    class EmbeddingModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embedding = nn.Embedding(128000, 4096)
            self.linear = nn.Linear(4096, 10)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            output: torch.Tensor = self.linear(self.embedding(x).mean(dim=1))
            return output

    metrics = summary(
        EmbeddingModel(),
        input_data=torch.zeros(2, 5, dtype=torch.long),
        verbose=0,
    )
    assert metrics.total_mult_adds == 2 * (4096 * 10 + 10)

    bag_metrics = summary(
        nn.EmbeddingBag(1000, 16),
        input_data=torch.zeros(2, 5, dtype=torch.long),
        verbose=0,
    )
    assert bag_metrics.total_mult_adds == 0


class PackedGRU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(10, 20)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        out, _ = self.gru(pack_padded_sequence(x, lengths))
        data: torch.Tensor = out.data
        return data


@pytest.mark.parametrize(
    ("model", "input_data", "steps"),
    [
        (nn.LSTM(10, 20, batch_first=True), [torch.randn(3, 5, 10)], 15),
        (nn.LSTM(10, 20), [torch.randn(5, 10)], 5),
        (PackedGRU(), [torch.randn(5, 3, 10), torch.tensor([5, 3, 2])], 10),
        (nn.LSTMCell(10, 20), [torch.randn(3, 10)], 3),
        (nn.RNNCell(10, 20), [torch.randn(10)], 1),
    ],
)
def test_rnn_mult_adds_count_each_step(
    model: nn.Module, input_data: list[torch.Tensor], steps: int
) -> None:
    results = summary(model, input_data=input_data, verbose=0)

    num_params = sum(param.numel() for param in model.parameters())
    assert results.total_mult_adds == steps * num_params


@pytest.mark.parametrize(
    "reparametrize",
    [
        weight_norm,
        spectral_norm,
        parametrizations.weight_norm,
        parametrizations.spectral_norm,
    ],
)
@pytest.mark.parametrize(
    ("layer", "input_size", "weight_name"),
    [
        (nn.Conv1d(8, 16, 3), (2, 8, 100), "weight"),
        (nn.ConvTranspose1d(8, 4, 4, stride=2), (2, 8, 50), "weight"),
        (nn.Linear(10, 20), (2, 7, 10), "weight"),
        (nn.LSTMCell(10, 20), (3, 10), "weight_hh"),
    ],
)
def test_reparametrized_layer_mult_adds_match_plain_layer(
    reparametrize: Callable[..., nn.Module],
    layer: nn.Module,
    input_size: tuple[int, ...],
    weight_name: str,
) -> None:
    expected = summary(layer, input_size=input_size, verbose=0)
    reparametrized = reparametrize(copy.deepcopy(layer), weight_name)

    results = summary(reparametrized, input_size=input_size, verbose=0)

    assert results.total_mult_adds == expected.total_mult_adds > 0
    assert results.total_output_bytes == expected.total_output_bytes > 0
    assert results.total_params == sum(p.numel() for p in reparametrized.parameters())


def test_parametrized_weight_mult_adds() -> None:
    class LowRank(nn.Module):
        def forward(self, left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
            return left @ right

        def right_inverse(self, weight: torch.Tensor) -> tuple[torch.Tensor, ...]:
            return weight[:, :2], weight[:2]

    linear = nn.Linear(30, 20, bias=False)
    register_parametrization(linear, "weight", LowRank())
    model = nn.Sequential(
        nn.Sequential(parametrizations.weight_norm(nn.Conv1d(8, 16, 3)), nn.ReLU()),
        linear,
    )
    col_names = ("output_size", "num_params", "mult_adds")

    results = summary(model, input_size=(2, 8, 32), col_names=col_names)
    summary(model, input_size=(2, 8, 32), col_names=col_names, depth=1)

    conv_mult_adds = (16 * 8 * 3 + 16) * 2 * 30
    assert results.total_mult_adds == conv_mult_adds + 20 * 30 * 2 * 16


def test_input_size_of_view_ignores_base_storage() -> None:
    dataset = torch.randn(1000, 10)

    owned = summary(nn.Linear(10, 1), input_data=dataset[:2].clone(), verbose=0)
    view = summary(nn.Linear(10, 1), input_data=dataset[:2], verbose=0)

    assert view.total_input == owned.total_input


@pytest.mark.parametrize(
    "class_name", ["Projection", "ConvProjection", "ConvTransposeProjection", "LinearConv"]
)
@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize(
    ("input_shape", "positions"),
    [
        ((5,), 1),
        ((2, 5), 2),
        ((2, 7, 5), 14),
        ((2, 3, 4, 5), 24),
        ((2, 0, 5), 0),
    ],
)
def test_linear_subclass_mult_adds_count_each_position(
    input_shape: tuple[int, ...], positions: int, bias: bool, class_name: str
) -> None:
    projection = type(class_name, (nn.Linear,), {})
    model = projection(5, 3, bias=bias)
    plain = nn.Linear(5, 3, bias=bias)
    plain.load_state_dict(model.state_dict())
    inputs = torch.randn(input_shape)
    torch.testing.assert_close(model(inputs), plain(inputs))

    result = summary(model, input_data=inputs, verbose=0)
    reference = summary(plain, input_data=inputs, verbose=0)
    num_params = sum(param.numel() for param in model.parameters())
    assert result.total_params == reference.total_params == num_params
    assert result.total_output_bytes == reference.total_output_bytes
    assert result.total_mult_adds == reference.total_mult_adds == positions * num_params
