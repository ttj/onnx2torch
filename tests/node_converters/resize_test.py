from typing import Any
from typing import Optional

import numpy as np
import onnx
import pytest
from onnx.helper import make_tensor_value_info
from onnx.mapping import NP_TYPE_TO_TENSOR_TYPE

from tests.utils.common import check_onnx_model
from tests.utils.common import make_model_from_nodes


def _test_resize(
    x: np.ndarray,
    scales: Optional[np.ndarray] = None,
    sizes: Optional[np.ndarray] = None,
    align_corners: bool = False,
    opset_version: int = 13,
    **kwargs,
) -> None:
    if align_corners:
        kwargs['coordinate_transformation_mode'] = 'align_corners'

    inputs = ['x', '']
    test_inputs = {'x': x}
    if scales is not None:
        test_inputs['scales'] = scales
        inputs.append('scales')
    else:
        inputs.append('')

    if sizes is not None:
        test_inputs['sizes'] = sizes
        inputs.append('sizes')
    else:
        inputs.append('')

    node = onnx.helper.make_node(op_type='Resize', inputs=inputs, outputs=['y'], **kwargs)

    outputs_info = [
        make_tensor_value_info(
            name='y',
            elem_type=NP_TYPE_TO_TENSOR_TYPE[x.dtype],
            shape=None,
        ),
    ]

    model = make_model_from_nodes(
        nodes=node,
        initializers={},
        inputs_example=test_inputs,
        outputs_info=outputs_info,
        opset_version=opset_version,
    )
    check_onnx_model(
        model,
        test_inputs,
        atol_onnx_torch=10**-6,
        atol_torch_cpu_cuda=10**-6,
    )


def _test_resize_v10(
    x: np.ndarray,
    scales: np.ndarray = None,
    mode: str = 'nearest',
) -> None:
    test_inputs = {'x': x, 'scales': scales}

    node = onnx.helper.make_node(op_type='Resize', inputs=list(test_inputs), outputs=['y'], mode=mode)

    outputs_info = [
        make_tensor_value_info(
            name='y',
            elem_type=NP_TYPE_TO_TENSOR_TYPE[x.dtype],
            shape=None,
        ),
    ]

    model = make_model_from_nodes(
        nodes=node,
        initializers={},
        inputs_example=test_inputs,
        outputs_info=outputs_info,
        opset_version=10,
    )
    check_onnx_model(
        model,
        test_inputs,
        atol_onnx_torch=10**-7,
        atol_torch_cpu_cuda=10**-7,
        atol_onnx_torch2onnx=0.0,
    )


_UPSAMPLE_SIZES = np.array([1, 1, 500, 500]).astype(np.int64)
_UPSAMPLE_SCALES = np.array([1.0, 1.0, 2.0, 2.0]).astype(np.float32)

_DOWNSAMPLE_SIZES = np.array([1, 1, 125, 125]).astype(np.int64)
_DOWNSAMPLE_SCALES = np.array([1.0, 1.0, 0.5, 0.5]).astype(np.float32)

_DATA = np.random.normal(scale=3.0, size=[1, 1, 250, 250]).astype(np.float32)


@pytest.mark.parametrize(
    'sizes,scales,mode,coordinate_transformation_mode',
    (
        (_UPSAMPLE_SIZES, None, 'linear', 'half_pixel'),
        (None, _UPSAMPLE_SCALES, 'linear', 'half_pixel'),
        (_DOWNSAMPLE_SIZES, None, 'linear', 'half_pixel'),
        (None, _DOWNSAMPLE_SCALES, 'linear', 'half_pixel'),
        (_UPSAMPLE_SIZES, None, 'nearest', 'asymmetric'),
        (None, _UPSAMPLE_SCALES, 'nearest', 'asymmetric'),
        (_DOWNSAMPLE_SIZES, None, 'nearest', 'asymmetric'),
        (None, _DOWNSAMPLE_SCALES, 'nearest', 'asymmetric'),
        (_UPSAMPLE_SIZES, None, 'cubic', 'half_pixel'),
        (None, _UPSAMPLE_SCALES, 'cubic', 'half_pixel'),
        (_DOWNSAMPLE_SIZES, None, 'cubic', 'half_pixel'),
        (None, _DOWNSAMPLE_SCALES, 'cubic', 'half_pixel'),
    ),
)
@pytest.mark.parametrize('opset_version', (18, 13))
def test_resize(  # pylint: disable=missing-function-docstring
    sizes: np.ndarray,
    scales: np.ndarray,
    mode: str,
    coordinate_transformation_mode: str,
    opset_version: int,
) -> None:
    _test_resize(
        x=_DATA,
        sizes=sizes,
        scales=scales,
        mode=mode,
        nearest_mode='floor',
        coordinate_transformation_mode=coordinate_transformation_mode,
        opset_version=opset_version,
    )


@pytest.mark.parametrize(
    'sizes,scales,mode,name,value',
    (
        (None, _DOWNSAMPLE_SCALES, 'linear', 'antialias', 1),
        (None, _UPSAMPLE_SCALES[2:], 'nearest', 'axes', [2, 3]),
        (_UPSAMPLE_SIZES, None, 'nearest', 'keep_aspect_ratio_policy', 'not_larger'),
    ),
)
def test_resize_opset18_unsupported_attributes(  # pylint: disable=missing-function-docstring
    sizes: Optional[np.ndarray],
    scales: Optional[np.ndarray],
    mode: str,
    name: str,
    value: Any,
) -> None:
    with pytest.raises(NotImplementedError, match=name):
        _test_resize(x=_DATA, sizes=sizes, scales=scales, opset_version=18, mode=mode, **{name: value})


@pytest.mark.parametrize('mode', ('nearest',))
def test_resize_v10(mode: str) -> None:  # pylint: disable=missing-function-docstring
    _test_resize_v10(x=_DATA, scales=_UPSAMPLE_SCALES, mode=mode)
    _test_resize_v10(x=_DATA, scales=_DOWNSAMPLE_SCALES, mode=mode)
