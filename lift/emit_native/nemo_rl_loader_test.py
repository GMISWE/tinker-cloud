"""NeMo RL's own loader builds the training dataset of an emitted config."""

import importlib.util
import json

import pytest
import yaml

if importlib.util.find_spec("nemo_rl") is None:
    pytest.skip("nemo_rl not installed", allow_module_level=True)

from nemo_rl.data.datasets import load_response_dataset, update_single_dataset_config
from nemo_rl.data.processors import PROCESSOR_REGISTRY

from lift.emit_native.nemo_rl_source_test import _emit
from lift.frontends.nemo_rl_dataset_test import _lift


def _loaded(tmp_path, dataset_name: str, rows: list[dict]):
    """The dataset NeMo RL builds from data.train of the config emitted for a
    file of `rows`, filled from data.default as examples/run_sft.py fills it."""
    path = tmp_path / "rows.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    lifted = _lift(tmp_path, {"dataset_name": dataset_name, "data_path": str(path)}, {})
    emitted, report = _emit(lifted.program, lifted.profile, lifted.assets)
    assert not report.stopped
    data = yaml.safe_load(emitted.yaml_text)["data"]
    train = dict(data["train"])
    update_single_dataset_config(train, data["default"])
    return load_response_dataset(train)


def test_loader_builds_a_response_dataset_with_the_sft_processor(tmp_path):
    """Catches an emitted config without its processor: NeMo RL then binds
    math_hf_data_processor, and the run is not the program's."""
    rows = [{"input": f"question {index}", "output": f"answer {index}"} for index in range(3)]
    dataset = _loaded(tmp_path, "ResponseDataset", rows)
    assert len(dataset.dataset) == 3
    assert dataset.processor is PROCESSOR_REGISTRY["sft_processor"]


def test_loader_builds_an_openai_format_dataset_of_the_files_rows(tmp_path):
    """Catches an openai_format config the class cannot be built from, or one
    whose loader changes the conversations."""
    rows = [
        {"messages": [{"role": "user", "content": f"question {index}"}, {"role": "assistant", "content": "answer"}]}
        for index in range(3)
    ]
    dataset = _loaded(tmp_path, "openai_format", rows)
    assert len(dataset.dataset) == 3
    assert [dataset.dataset[index]["messages"] for index in range(3)] == [row["messages"] for row in rows]
    assert dataset.processor is PROCESSOR_REGISTRY["sft_processor"]
