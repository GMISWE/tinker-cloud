"""The generate route's warning for a response that holds a floored sampled logprob.

Runs with the route's own tests (test_generate_route.py names the command)."""

import unittest

from vllm.logprobs import Logprob
from vllm.outputs import CompletionOutput, RequestOutput

from test_generate_route import PROMPT, FakeEngine, body, client
from tinkercloud_vllm_plugin import CLAMPED_LOGPROB


class FiniteEngine:
    """Answers with one sequence of two tokens whose logprobs are finite, the floor's own value among them."""

    async def generate(self, prompt, params, request_id, *, lora_request=None):
        output = CompletionOutput(index=0, text="", token_ids=[5, 6], cumulative_logprob=None,
                                  logprobs=[{5: Logprob(-0.5)}, {6: Logprob(-1e30)}], finish_reason="length")
        yield RequestOutput(request_id=request_id, prompt=None, prompt_token_ids=PROMPT,
                            prompt_logprobs=None, outputs=[output], finished=True)


class FlooredCountTest(unittest.TestCase):
    def test_a_floored_sampled_logprob_is_counted_in_one_warning(self):
        """Regression guarded: the route floored a sampled logprob that was not finite and said
        nothing, so a rollout trained against -9999 with no trace of it. FakeEngine answers with four
        sampled tokens, one of them at -inf; its alternatives and prompt logprobs are not counted."""
        with self.assertLogs("tinkercloud_vllm_plugin", level="WARNING") as logs:
            r = client(FakeEngine()).post("/tinkercloud/v1/generate", json=body(
                sampling_params={"n": 2, "max_tokens": 2, "logprobs": 0, "prompt_logprobs": 1}))
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(len(logs.records), 1)
        self.assertEqual(logs.records[0].levelname, "WARNING")
        message = logs.records[0].getMessage()
        self.assertIn(f"request {r.json()['request_id']}:", message)
        self.assertIn(f"floored 1 of 4 sampled logprobs that were not finite to {CLAMPED_LOGPROB}", message)

    def test_a_response_with_finite_logprobs_logs_nothing(self):
        """Regression guarded: a warning on every response, or on a finite logprob below the floor,
        which the route passes on as it is."""
        with self.assertNoLogs("tinkercloud_vllm_plugin", level="WARNING"):
            r = client(FiniteEngine()).post("/tinkercloud/v1/generate", json=body())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(r.json()["choices"][0]["logprobs"]["content"][1]["logprob"], -1e30)
