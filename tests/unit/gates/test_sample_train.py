"""Offline tests for the SAMPLE_TRAIN_PARITY trace: the verdict on written rows, and execute() against a
stand-in client whose trainer and sampler read the same weights or do not."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import pytest

from gates import comparators, invariants, runner
from gates.traces.sample_train import SampleTrain, verdict
from tests.fakes.gates import CannedRows, StubDriver

E0 = comparators.REGISTRY["e0_bitwise"]
ULP = 2**-22  # one float32 step at magnitude 2


def rows_for(initial_gap=0.0, stepped_gap=0.0, repeat_gap=0.0, move=0.5):
    """Two sequences a phase; each gap is added to the last token of the last sequence only."""
    def off(gap):
        return [[-1.0, -2.0], [-0.5, -3.0 + gap]]

    initial = {"arm": "INITIAL", "tokens": [[5, 6], [7, 8]], "sampler": off(initial_gap), "trainer": off(0.0),
               "trainer_repeat": off(repeat_gap)}
    stepped = {"arm": "STEPPED", "tokens": [[5, 9], [7, 1]], "sampler": off(stepped_gap), "trainer": off(0.0),
               "trainer_repeat": off(0.0), "initial_tokens_rescored": off(move)}
    return [initial, stepped]


class TestVerdict:
    @pytest.mark.parametrize(
        "rows, outcome, passed",
        [
            # catches a comparison that needs more than equality to pass
            (rows_for(), "KL0", True),
            # catches a tolerance, and a check of the first token or sequence only: one ulp on the last one
            (rows_for(initial_gap=ULP), "GAP", False),
            # catches a gate that looks at the new adapter only
            (rows_for(stepped_gap=ULP), "GAP_AFTER_STEP", False),
            # catches a nondeterministic trainer reported as a sampler gap
            (rows_for(initial_gap=ULP, repeat_gap=ULP), "TRAINER_NOT_REPEATABLE", None),
            # catches a pass that a sampler on the old weights would get too
            (rows_for(move=0.0), "WEIGHTS_DID_NOT_MOVE", None),
        ],
    )
    def test_outcome(self, rows, outcome, passed):
        v = verdict(rows, E0)
        assert (v["outcome"], v["passed"]) == (outcome, passed)

    def test_nan_on_both_sides_is_not_parity(self):
        # E0 compares repr, and repr(nan) == repr(nan)
        rows = rows_for()
        for key in ("sampler", "trainer", "trainer_repeat"):
            rows[0][key][0][0] = math.nan
        v = verdict(rows, E0)
        assert (v["outcome"], v["passed"]) == ("NON_FINITE", False)

    def test_a_nan_in_the_moved_control_is_not_parity(self):
        # nan is truthy: it read as a step that moved the logprobs
        rows = rows_for()
        rows[1]["initial_tokens_rescored"][0][0] = math.nan
        v = verdict(rows, E0)
        assert (v["outcome"], v["passed"]) == ("NON_FINITE", False)

    def test_the_sign_of_a_zero_logprob_is_no_gap(self):
        # a token of probability 1: a negated cross entropy gives -0.0, a log-softmax 0.0
        rows = rows_for()
        rows[0]["sampler"][0][0] = 0.0
        rows[0]["trainer"][0][0] = rows[0]["trainer_repeat"][0][0] = -0.0
        assert verdict(rows, E0)["outcome"] == "KL0"

    def test_a_gap_in_both_phases_is_told_apart(self):
        # catches the larger STEPPED gap (a failed weight sync) told as the new adapter's
        v = verdict(rows_for(initial_gap=0.25, stepped_gap=3.0), E0)
        assert "max |gap|=2.500e-01; after one step 1 of 4, max |gap|=3.000e+00" in v["verdict"]

    def test_the_kl_estimates_are_the_cookbooks(self):
        # sampler minus trainer: 0.4 on one of 4 tokens. Catches a flipped sign and a missing half
        v = verdict(rows_for(initial_gap=0.4), E0)
        assert v["initial"]["kl_v1"] == pytest.approx(0.1)
        assert v["initial"]["kl_v2"] == pytest.approx(0.02)

    def test_a_missing_trainer_logprob_raises(self):
        # catches a zip that drops the tail, which would compare misaligned or fewer tokens
        rows = rows_for()
        rows[0]["trainer"][1].pop()
        with pytest.raises(ValueError, match="zip"):
            verdict(rows, E0)


class Client:
    """A model whose logprob of a token is -(token % 97) - weights - position / 1024. `sync` says whether a
    sampler made after a step gets the new weights."""

    model_id = "model_1"

    def __init__(self, sync=True):
        self.sync, self.weights, self.published = sync, 0.0, 0.0

    def _logprob(self, token, position, weights):
        return -float(token % 97) - weights - position / 1024

    def save_weights_and_get_sampling_client(self):
        if self.sync:
            self.published = self.weights
        return self._done(SimpleNamespace(sample=self._sample))

    def _sample(self, prompt, sampling_params, num_samples):
        start = prompt.length
        # as a real model may, it ends at EOS after one token unless the caller turned every stop off
        count = sampling_params.max_tokens if sampling_params.stop == [] else 1
        tokens = [start + i for i in range(count)]
        logprobs = [self._logprob(t, start + i, self.published) for i, t in enumerate(tokens)]
        return self._done(SimpleNamespace(sequences=[SimpleNamespace(tokens=tokens, logprobs=logprobs)]))

    def forward(self, datums, loss_fn):
        outputs = []
        for d in datums:
            targets = d.loss_fn_inputs["target_tokens"].data
            logprobs = [self._logprob(t, i + 1, self.weights) for i, t in enumerate(targets)]
            outputs.append({"logprobs": SimpleNamespace(data=logprobs)})
        return self._done(SimpleNamespace(loss_fn_outputs=outputs))

    def forward_backward(self, datums, loss_fn):
        return self._done(None)

    @staticmethod
    def _done(value):
        return SimpleNamespace(result=lambda: value)


class Driver(StubDriver):
    def __init__(self, client):
        super().__init__()
        self.client = client

    def create_training_client(self, base_model, rank, seed):
        return self.client

    def optim_step(self, model_id, lr):
        self.client.weights += 0.25
        return {}


class TestExecute:
    """The position term makes a trainer slice off by one token a gap; the stand-in needs the SDK's types."""

    def _outcome(self, client):
        pytest.importorskip("torch")
        trace = SampleTrain(n=3, seq=8)
        rows = trace.execute(Driver(client))
        assert trace.created_models == ["model_1"]
        return trace.verdict(rows, E0)

    def test_the_sampled_tokens_line_up_with_the_trainers(self):
        v = self._outcome(Client())
        assert v["outcome"] == "KL0"
        assert v["initial"]["tokens"] == v["stepped"]["tokens"] == 24

    def test_a_sampler_left_on_the_old_weights_fails(self):
        v = self._outcome(Client(sync=False))
        assert v["outcome"] == "GAP_AFTER_STEP"
        assert v["stepped"]["mean_abs_gap"] == pytest.approx(v["step_mean_abs_move"])


class StubTrace(CannedRows, SampleTrain):
    pass


def test_the_runner_writes_a_verdict_that_fits_the_schema(tmp_path):
    doc = runner.run(invariants.get("SAMPLE_TRAIN_PARITY"), StubTrace(rows_for()), tag="stub",
                     out_dir=str(tmp_path), expect="KL0", driver=StubDriver())
    schema = json.loads((Path(runner.__file__).parent / "verdicts" / "schema.json").read_text())
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(doc, schema)
    assert doc["passed"] is True and doc["expect_met"] is True
