from typing import List
from typing import Optional

import numpy as np
import onnx
import pytest
import torch
from onnx.helper import make_tensor_value_info
from onnx.mapping import NP_TYPE_TO_TENSOR_TYPE

from onnx2torch.node_converters.split import OnnxSplit18
from tests.utils.common import check_onnx_model
from tests.utils.common import make_model_from_nodes


def _test_split(
    x: np.ndarray,
    expected_output: List[np.ndarray],
    opset_version: int,
    **kwargs,
) -> None:
    inputs = [
        'x',
    ]
    test_inputs = {'x': x}

    if opset_version >= 13 and kwargs.get('split') is not None:
        split = kwargs.pop('split')
        test_inputs['split'] = split
        inputs.append('split')

    node = onnx.helper.make_node(
        op_type='Split',
        inputs=inputs,
        outputs=[f'output_{i}' for i, _ in enumerate(expected_output)],
        **kwargs,
    )

    outputs_info = [
        make_tensor_value_info(
            name=f'output_{i}',
            elem_type=NP_TYPE_TO_TENSOR_TYPE[out.dtype],
            shape=out.shape,
        )
        for i, out in enumerate(expected_output)
    ]

    model = make_model_from_nodes(
        nodes=node,
        initializers={},
        inputs_example=test_inputs,
        outputs_info=outputs_info,
        opset_version=opset_version,
    )
    check_onnx_model(model, test_inputs)


INPUT_1D = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).astype(np.float32)
INPUT_2D = np.array([[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], [7.0, 8.0, 9.0, 10.0, 11.0, 12.0]]).astype(np.float32)

EMPTY_INPUT = np.array([]).astype(np.float32)
EXPECTED_EMPTY_OUT = [np.array([]).astype(np.float32), np.array([]).astype(np.float32), np.array([]).astype(np.float32)]


@pytest.mark.parametrize(
    'input_array,expected_out,axis,split',
    (
        (INPUT_1D, np.split(INPUT_1D, 3), None, None),
        (INPUT_1D, np.split(INPUT_1D, 3), 0, None),
        (INPUT_1D, np.split(INPUT_1D, [2]), None, np.array([2, 4]).astype(np.int64)),
        (INPUT_1D, np.split(INPUT_1D, [2]), 0, np.array([2, 4]).astype(np.int64)),
        (INPUT_2D, np.split(INPUT_2D, 2, axis=1), 1, None),
        (INPUT_2D, np.split(INPUT_2D, [2], axis=1), 1, np.array([2, 4]).astype(np.int64)),
        (EMPTY_INPUT, EXPECTED_EMPTY_OUT, None, np.array([0, 0, 0]).astype(np.int64)),
    ),
)
@pytest.mark.parametrize('opset_version', (13, 11, 2))
def test_split(  # pylint: disable=missing-function-docstring
    input_array: np.ndarray,
    expected_out: List[np.ndarray],
    axis: Optional[int],
    split: Optional[np.ndarray],
    opset_version: int,
) -> None:
    kwargs = {}
    if axis is not None:
        kwargs['axis'] = axis
    if split is not None:
        kwargs['split'] = split

    _test_split(input_array, expected_out, opset_version=opset_version, **kwargs)


@pytest.mark.parametrize(
    'input_array,expected_out,axis,split',
    (
        (INPUT_1D, np.split(INPUT_1D, [2]), None, np.array([2, 4]).astype(np.int64)),
        (INPUT_2D, np.split(INPUT_2D, [1, 3], axis=1), 1, np.array([1, 2, 3]).astype(np.int64)),
        (INPUT_2D, np.split(INPUT_2D, [1, 3], axis=1), -1, np.array([1, 2, 3]).astype(np.int64)),
    ),
)
def test_split_opset18_sizes(  # pylint: disable=missing-function-docstring
    input_array: np.ndarray,
    expected_out: List[np.ndarray],
    axis: Optional[int],
    split: np.ndarray,
) -> None:
    kwargs = {} if axis is None else {'axis': axis}
    _test_split(input_array, expected_out, opset_version=18, split=split, **kwargs)


@pytest.mark.parametrize(
    'length,num_outputs',
    (
        (6, 3),
        (7, 3),  # 3, 3, 1
        (5, 2),  # 3, 2
        (4, 1),
        (9, 5),  # 2, 2, 2, 2, 1
    ),
)
@pytest.mark.parametrize('axis', (0, 1, -1))
def test_split_opset18_num_outputs(  # pylint: disable=missing-function-docstring
    length: int,
    num_outputs: int,
    axis: int,
) -> None:
    shape = [2, 3]
    shape[axis] = length
    input_array = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)

    chunk = -(-length // num_outputs)
    expected_out = np.split(input_array, [chunk * i for i in range(1, num_outputs)], axis=axis)

    _test_split(input_array, expected_out, opset_version=18, num_outputs=num_outputs, axis=axis)


def test_split_opset18_too_many_outputs() -> None:  # pylint: disable=missing-function-docstring
    # Chunks of ceil(5 / 4) = 2 use up the axis before the fourth output.
    with pytest.raises(ValueError, match='cannot be split'):
        OnnxSplit18(axis=0, num_splits=4)(torch.arange(5))
