"""Every field the installed SDK can send is one the server reads, or one listed below.

A request model the SDK shapes keeps pydantic's default and ignores a field it does not declare, so a newer SDK's
field never fails a call. The price is that a field with a meaning would vanish without a word. This test catches
that for the installed SDK: it fails when the SDK sends a field the server neither declares (and so serves, or
refuses by name) nor lists here as harmless.

Catches: an SDK upgrade that adds a field with a meaning (a sampling parameter, a loss input) the server then drops,
which every other test passes because no test sends it.
"""
import inspect

import tinker.types as tinker_types
from pydantic import BaseModel

from tinkercloud.training.models import requests as server

# SDK field -> why the server need not read it. A field here has no meaning the server could honour or refuse.
HARMLESS = {
    **{f"{m}.type": "a request-kind tag; the route already says the kind" for m in (
        "CreateModelRequest", "GetInfoRequest", "LoadWeightsRequest", "OptimStepRequest", "SampleRequest",
        "SaveWeightsForSamplerRequest", "SaveWeightsRequest")},
    "OptimStepRequest.optim_params": "the SDK's model_serializer sends it as adam_params or optimizer_params",
}
# SDK model -> the server model of the route the SDK sends it to, where the names differ.
SERVER_MODEL = {"SampleRequest": "ASampleRequest"}


def _models(module):
    return {name: cls for name, cls in inspect.getmembers(module, inspect.isclass)
            if issubclass(cls, BaseModel) and cls is not BaseModel}


def _pairs():
    sdk, ours = _models(tinker_types), _models(server)
    return [(name, sdk[name], ours[SERVER_MODEL.get(name, name)]) for name in sorted(sdk.keys() & ours.keys())]


def _wire_names(cls):
    """The keys a model's fields take in JSON: the serialization alias, else the alias, else the name."""
    return {f.serialization_alias or f.alias or name: name for name, f in cls.model_fields.items()}


def test_the_sdk_and_the_server_share_their_request_models():
    """Catches a rename on either side that would leave the field check below with nothing to compare."""
    names = {name for name, _, _ in _pairs()}
    # forward and forward_backward read their raw body (JSON or proto) themselves: no model to compare
    wanted = {"CreateModelRequest", "SampleRequest", "SamplingParams", "OptimStepRequest", "AdamParams",
              "LoraConfig"}
    assert wanted <= names, sorted(wanted - names)


def test_every_sdk_field_is_read_by_the_server_or_listed_as_harmless():
    unclassified = []
    for name, sdk_cls, server_cls in _pairs():
        read = set(_wire_names(server_cls)) | set(server_cls.model_fields)
        for wire, field in _wire_names(sdk_cls).items():
            if wire not in read and f"{name}.{field}" not in HARMLESS:
                unclassified.append(f"{name}.{field}")
    assert not unclassified, (
        "the SDK sends fields the server drops without a word; serve each, declare it and refuse it by name, "
        f"or list it in HARMLESS with the reason: {unclassified}")


def test_every_harmless_entry_is_a_field_the_sdk_sends():
    """Catches a HARMLESS entry left behind once the SDK drops the field or the server starts reading it."""
    pairs = {name: (sdk_cls, server_cls) for name, sdk_cls, server_cls in _pairs()}
    stale = []
    for entry in HARMLESS:
        name, field = entry.split(".", 1)
        sdk_cls, server_cls = pairs[name]
        if field not in sdk_cls.model_fields or field in server_cls.model_fields:
            stale.append(entry)
    assert not stale, stale
