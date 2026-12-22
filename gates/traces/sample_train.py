"""SAMPLE_TRAIN_PARITY: does the trainer give a sampled token the logprob the sampler gave it?

Two phases on one model, each: publish the weights to a sampler, sample every prompt at temperature 1
(requests in flight together, prompts of different lengths), then score all the sampled sequences in one
trainer `forward`. The same tokens under the same weights must have the same logprobs, bit for bit.

  INITIAL  the new adapter, which leaves the base model's outputs unchanged: base weights, kernels, precision
  STEPPED  after one real optimizer step: the adapter's own path, and whether its weights reached the sampler

Two controls run in STEPPED or in both phases. The trainer scores each batch twice: a trainer that disagrees with
itself cannot agree with a sampler. After the step it also scores INITIAL's tokens again: when none of their
logprobs moved, STEPPED could not have seen a sampler still on the old weights.

  KL0                     every token agrees in both phases
  GAP                     tokens disagree already in INITIAL
  GAP_AFTER_STEP          only STEPPED disagrees: the adapter's path or the weight sync
  TRAINER_NOT_REPEATABLE  undecided: the trainer's two scorings of one batch disagree
  NON_FINITE              a logprob is NaN or infinite
  WEIGHTS_DID_NOT_MOVE    undecided: the step changed no logprob
"""

import math
import time
from dataclasses import dataclass, field

INITIAL = "INITIAL"
STEPPED = "STEPPED"

OUTCOME_VERDICTS = {
    "KL0": "KL0: sampler and trainer logprobs are bit-identical on all {tokens} sampled tokens, before and after a step",
    "GAP": "GAP: {initial_mismatches} of {initial_tokens} tokens disagree on the new adapter, max |gap|={initial_max_gap:.3e}; "
    "after one step {stepped_mismatches} of {stepped_tokens}, max |gap|={stepped_max_gap:.3e}",
    "GAP_AFTER_STEP": (
        "GAP AFTER THE STEP: the new adapter agrees bit for bit; after one step {stepped_mismatches} of "
        "{stepped_tokens} tokens disagree, max |gap|={stepped_max_gap:.3e} -- the adapter's path or the weight sync"
    ),
    "TRAINER_NOT_REPEATABLE": "INCONCLUSIVE: the trainer is not repeatable, two scorings of one batch under the same weights disagree",
    "NON_FINITE": "NON-FINITE: a sampler or trainer logprob is NaN or infinite",
    "WEIGHTS_DID_NOT_MOVE": (
        "INCONCLUSIVE: the optimizer step moved no trainer logprob, so a sampler on the old weights would pass too"
    ),
}


@dataclass
class SampleTrain:
    model: str = "Qwen/Qwen2.5-0.5B"
    rank: int = 32
    seq: int = 64  # tokens sampled per prompt, and the longest prompt
    n: int = 8
    seed: int | None = None
    lr: float = 1e-3
    name: str = "sample_train"
    # models this trace created; the runner deletes them when the gate ends
    created_models: list[str] = field(default_factory=list)

    def params(self) -> dict:
        return {
            "model": self.model,
            "rank": self.rank,
            "seq": self.seq,
            "n_prompts": self.n,
            "seed": self.seed,
            "lr": self.lr,
        }

    def prompts(self) -> list[list[int]]:
        """Synthetic prompts, each one token shorter than the one before it."""
        from gates.traces.common import synthetic_token_rows

        if self.n >= self.seq:
            raise ValueError(f"n ({self.n}) must be below seq ({self.seq}): prompt i has seq - i tokens")
        return [row[: self.seq - i] for i, row in enumerate(synthetic_token_rows(self.n, self.seq))]

    def execute(self, driver) -> list[dict]:
        """One row per phase: per sequence, the sampler's logprobs and the trainer's two scorings of its tokens."""
        from gates.traces.common import synthetic_lm_datums

        tc = driver.create_training_client(base_model=self.model, rank=self.rank, seed=self.seed)
        self.created_models.append(tc.model_id)
        prompts = self.prompts()

        initial = self._phase(tc, INITIAL, prompts)
        tc.forward_backward(synthetic_lm_datums(self.n, self.seq), "cross_entropy").result()
        driver.optim_step(tc.model_id, lr=self.lr)
        stepped = self._phase(tc, STEPPED, prompts)
        stepped["initial_tokens_rescored"] = _trainer_logprobs(tc, prompts, initial["tokens"])
        return [initial, stepped]

    def _phase(self, tc, arm: str, prompts: list[list[int]]) -> dict:
        from tinker import types

        t0 = time.time()
        sampler = tc.save_weights_and_get_sampling_client().result()
        # stop=[]: EOS does not end a sequence, so every phase compares n * seq tokens
        params = types.SamplingParams(temperature=1.0, max_tokens=self.seq, stop=[])
        futures = [
            sampler.sample(prompt=types.ModelInput.from_ints(p), sampling_params=params, num_samples=1)
            for p in prompts
        ]
        sequences = [f.result().sequences[0] for f in futures]
        tokens = [[int(t) for t in s.tokens] for s in sequences]
        row = {
            "arm": arm,
            "tokens": tokens,
            "sampler": [[float(x) for x in s.logprobs] for s in sequences],
            "trainer": _trainer_logprobs(tc, prompts, tokens),
            "trainer_repeat": _trainer_logprobs(tc, prompts, tokens),
            "s": round(time.time() - t0, 1),
        }
        print(f"  {arm:8s} {sum(map(len, tokens))} tokens ({row['s']}s)", flush=True)
        return row

    def verdict(self, rows: list[dict], comparator) -> dict:
        return verdict(rows, comparator)


def _trainer_logprobs(tc, prompts: list[list[int]], sampled: list[list[int]]) -> list[list[float]]:
    """The trainer's logprob of each sampled token, all sequences in one `forward`."""
    import torch
    from tinker import types

    datums = []
    for prompt, tokens in zip(prompts, sampled, strict=True):
        full = prompt + tokens
        datums.append(
            types.Datum(
                model_input=types.ModelInput.from_ints(full[:-1]),
                loss_fn_inputs={
                    "weights": types.TensorData.from_torch(torch.ones(len(full) - 1, dtype=torch.float32)),
                    "target_tokens": types.TensorData.from_torch(torch.tensor(full[1:], dtype=torch.long)),
                },
            )
        )
    outputs = tc.forward(datums, "cross_entropy").result().loss_fn_outputs
    return [
        [float(x) for x in out["logprobs"].data][len(prompt) - 1 :]
        for prompt, out in zip(prompts, outputs, strict=True)
    ]


def _pairs(a: list[list[float]], b: list[list[float]]) -> list[tuple[float, float]]:
    # + 0.0 turns -0.0 into 0.0: one probability, which E0's repr would tell apart
    return [(p + 0.0, q + 0.0) for x, y in zip(a, b, strict=True) for p, q in zip(x, y, strict=True)]


def _gap(pairs: list[tuple[float, float]], comparator) -> dict:
    """How far (sampler, trainer) pairs are apart. The two KL estimates are the ones the
    cookbook logs as optim/kl_sample_train_v1 and _v2."""
    diffs = [s - t for s, t in pairs]
    return {
        "tokens": len(pairs),
        "mismatches": sum(not comparator(s, t).passed for s, t in pairs),
        "max_abs_gap": max(map(abs, diffs)),
        "mean_abs_gap": sum(map(abs, diffs)) / len(diffs),
        "kl_v1": sum(diffs) / len(diffs),
        "kl_v2": sum(d * d for d in diffs) / len(diffs) / 2,
    }


def verdict(rows: list[dict], comparator) -> dict:
    """Pure function of the observation rows. Sequences or logprobs that do not pair up raise."""
    initial, stepped = rows
    if (initial["arm"], stepped["arm"]) != (INITIAL, STEPPED):
        raise ValueError(f"expected the rows {INITIAL}, {STEPPED}; got {[r['arm'] for r in rows]}")
    gaps = [_gap(_pairs(r["sampler"], r["trainer"]), comparator) for r in rows]
    repeats = [pair for r in rows for pair in _pairs(r["trainer"], r["trainer_repeat"])]
    rescored = _pairs(initial["trainer"], stepped["initial_tokens_rescored"])
    moved = [abs(a - b) for a, b in rescored]
    observed = [x for pairs in (*(_pairs(r["sampler"], r["trainer"]) for r in rows), rescored) for p in pairs for x in p]

    if not all(map(math.isfinite, observed)):
        outcome = "NON_FINITE"
    elif not all(comparator(a, b).passed for a, b in repeats):
        outcome = "TRAINER_NOT_REPEATABLE"
    elif gaps[0]["mismatches"]:
        outcome = "GAP"
    elif gaps[1]["mismatches"]:
        outcome = "GAP_AFTER_STEP"
    elif not any(moved):
        outcome = "WEIGHTS_DID_NOT_MOVE"
    else:
        outcome = "KL0"

    return {
        "outcome": outcome,
        "verdict": OUTCOME_VERDICTS[outcome].format(
            tokens=gaps[0]["tokens"] + gaps[1]["tokens"],
            initial_tokens=gaps[0]["tokens"],
            initial_mismatches=gaps[0]["mismatches"],
            stepped_tokens=gaps[1]["tokens"],
            stepped_mismatches=gaps[1]["mismatches"],
            initial_max_gap=gaps[0]["max_abs_gap"],
            stepped_max_gap=gaps[1]["max_abs_gap"],
        ),
        "passed": None if outcome in ("TRAINER_NOT_REPEATABLE", "WEIGHTS_DID_NOT_MOVE") else outcome == "KL0",
        "delta": max(g["max_abs_gap"] for g in gaps),
        "initial": gaps[0],
        "stepped": gaps[1],
        # a STEPPED gap about this large is what a sampler left on the old weights would show
        "step_mean_abs_move": sum(moved) / len(moved),
    }
