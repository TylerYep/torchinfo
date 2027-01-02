from typing import cast, override

import pytest
import torch

from tests.fixtures.models import CustomParameter, EdgeCaseModel, IdentityModel
from torchinfo import summary


def test_invalid_user_params() -> None:
    test = IdentityModel()

    with pytest.raises(ValueError):
        summary(test, verbose=4)
    with pytest.raises(ValueError):
        summary(test, input_size=(1, 28, 28), col_names=("invalid_name",))
    with pytest.raises(ValueError):
        summary(test, col_width=0)
    with pytest.raises(ValueError):
        summary(test, row_settings=("invalid_name",))
    with pytest.raises(ValueError):
        summary(test, col_names=("output_size",))
    with pytest.raises(RuntimeError):
        summary(test, (1, 28, 28), torch.randn(1, 28, 28))
    with pytest.raises(RuntimeError):
        summary(test, input_size=(1, 28, 28), device="lol")  # ty: ignore[invalid-argument-type]
    with pytest.raises(RuntimeError):
        summary(test, device=torch.device("lol"))


def test_incorrect_model_forward() -> None:
    # Warning: these tests always raise RuntimeError.
    with pytest.raises(RuntimeError):
        summary(EdgeCaseModel(throw_error=True), input_size=(5, 1, 28, 28))
    with pytest.raises(RuntimeError):
        summary(EdgeCaseModel(return_str=True), input_size=(5, 1, 28, 28))
    with pytest.raises(RuntimeError):
        summary(EdgeCaseModel(return_class=True), input_size=(5, 1, 28, 28))
    with pytest.raises(RuntimeError):
        summary(
            EdgeCaseModel(throw_error=True), input_data=[[[torch.randn(1, 28, 28)]]]
        )


def test_input_size_possible_exceptions() -> None:
    test = CustomParameter(2, 3)

    with pytest.raises(ValueError):
        summary(test, input_size=[(3, 0)])
    with pytest.raises(TypeError):
        summary(test, input_size={0: 1})  # ty: ignore[invalid-argument-type]
    with pytest.raises(TypeError):
        summary(test, input_size="hello")


def test_forward_pass_exception() -> None:
    input_size = (1, 1, 28, 28)
    summary(EdgeCaseModel(throw_error=False), input_size=input_size)
    with pytest.raises(RuntimeError):
        summary(EdgeCaseModel(throw_error=True), input_size=input_size)


def test_failed_keyword_device_transfer_does_not_leave_hooks() -> None:
    class KeywordModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.linear = torch.nn.Linear(2, 2)

        @override
        def forward(self, x: torch.Tensor, *, bias: torch.Tensor) -> torch.Tensor:
            result: torch.Tensor = cast(torch.Tensor, self.linear(x))
            return result + bias

    model = KeywordModel()
    handle = model.linear.register_forward_hook(lambda _module, _inputs, _output: None)
    before = [
        (set(module._forward_pre_hooks), set(module._forward_hooks))
        for module in model.modules()
    ]

    try:
        with pytest.raises(NotImplementedError, match="meta tensor"):
            summary(
                model,
                input_size=(1, 2),
                device=torch.device("cpu"),
                bias=torch.empty(1, 2, device="meta"),
                verbose=0,
            )
        assert [
            (set(module._forward_pre_hooks), set(module._forward_hooks))
            for module in model.modules()
        ] == before

        result = summary(
            model,
            input_size=(1, 2),
            device=torch.device("cpu"),
            bias=torch.zeros(1, 2),
            verbose=0,
        )
        assert result.total_params == 6
        assert [
            (set(module._forward_pre_hooks), set(module._forward_hooks))
            for module in model.modules()
        ] == before
    finally:
        handle.remove()
