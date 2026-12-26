"""Allowed non-finite result values have JSON names and retain their proto view."""
import asyncio
import json
import math
from unittest.mock import Mock

import numpy as np
from tinker import types
from tinker.lib._pydantic_conv import deserialize_json_response
from tinker.proto.response_conv import deserialize_proto_response

from tinkercloud.training.models.responses import validate_result
from tinkercloud.training.proto import PROTO_CONTENT_TYPE
from tinkercloud.training.proto.response_conv import serialize_result, stored_forward_backward_result
from tinkercloud.training.routers.futures import _completed_response, _sample_response
from tinkercloud.training.storage.sample_futures import SampleFuture, SampleFutureStore


def test_completed_step_metrics_have_json_names_that_the_sdk_reads_as_floats():
    """Catches the ordinary completed-result branch; optim_step has no proto view even on Accept proto."""
    result = validate_result("optim_step", {"metrics": {"positive": math.inf, "negative": -math.inf,
                                                       "undefined": math.nan, "finite": 1.25}})
    for accept in ("application/json", PROTO_CONTENT_TYPE):
        response = asyncio.run(_completed_response({"operation": "optim_step", "result": result}, accept))
        assert response.status_code == 200
        body = json.loads(response.body)
        assert body == {"metrics": {"positive": "inf", "negative": "-inf", "undefined": "nan", "finite": 1.25}}
        parsed = deserialize_json_response(body, types.OptimStepResponse)
        assert parsed.metrics["positive"] == math.inf and parsed.metrics["negative"] == -math.inf
        assert math.isnan(parsed.metrics["undefined"]) and parsed.metrics["finite"] == 1.25
    assert result["metrics"]["positive"] == math.inf


def test_a_restored_forward_tensor_names_non_finite_logprobs_only_in_json():
    """Catches returning reconstructed forward tensors before normalizing the JSON result."""
    result, proto = stored_forward_backward_result(validate_result("forward", {
        "loss_fn_output_type": "cross_entropy", "metrics": {"loss:sum": 0.25},
        "loss_fn_outputs": [{"logprobs": {"data": np.array([-math.inf, -0.25], dtype=np.float32),
                                         "shape": [2], "dtype": "float32"}}]}))
    future = {"operation": "forward", "result": result, "result_proto": proto}
    response = asyncio.run(_completed_response(future, "application/json"))
    assert json.loads(response.body)["loss_fn_outputs"][0]["logprobs"]["data"] == ["-inf", -0.25]
    assert asyncio.run(_completed_response(future, PROTO_CONTENT_TYPE)).body == proto


def test_a_sample_names_non_finite_logprobs_including_topk_pairs_without_changing_the_result():
    """Catches the in-memory response branch and tuple-valued top-k pairs left unvisited by a list-only walk."""
    result = validate_result("asample", {"sequences": [{"tokens": [1], "stop_reason": "length",
        "logprobs": [-math.inf], "topk_sample_logprobs": [[(1, -math.inf)]]}], "prompt_logprobs": [None, -0.25]})
    proto = serialize_result("asample", result)
    store = Mock(spec=SampleFutureStore)
    future = Mock(spec=SampleFuture, request_id="sample", status="completed",
                  result=result, result_proto=proto, failed_response=None)
    response = asyncio.run(_sample_response(future, "application/json", store))
    body = json.loads(response.body)
    assert body["sequences"][0]["logprobs"] == ["-inf"]
    assert body["sequences"][0]["topk_sample_logprobs"] == [[[1, "-inf"]]]
    proto_response = asyncio.run(_sample_response(future, PROTO_CONTENT_TYPE, store))
    assert proto_response.body == proto
    parsed = deserialize_proto_response(proto_response.body, types.SampleResponse)
    assert parsed.sequences[0].logprobs == [-math.inf]
    assert parsed.sequences[0].topk_logprobs == [[(1, -math.inf)]]
    assert parsed.prompt_logprobs == [None, -0.25]
    assert future.result is result and result["sequences"][0]["logprobs"] == [-math.inf]
    assert store.mark_retrieved.call_count == 2
    store.mark_retrieved.assert_called_with("sample")
