"""G-SC: sampling contract on a live server (specs/016 task 2.8; API-CONTRACT S4-S7).

Runs the same assertions as tests/conformance/test_sampling_contract.py against a
real backend with a real tokenizer, on a fresh model that is deleted at the end, and
one the fake backend cannot hold, since it has no EOS: stop=[] runs a chat reply
past EOS. That check needs a tokenizer with a chat template.

  TINKER_BASE_URL=http://127.0.0.1:8001 python scripts/gates/g_sampling_contract.py \
      --base-model Qwen/Qwen2.5-0.5B-Instruct --out /data/gsc_nemorl.json

Checks: token stop -> last token is the stop id; string stop -> string in decoded
output; stop=[] -> a reply that ends at EOS by default runs to max_tokens with
stop_reason "length"; max_tokens 8192 accepted (the old 4096 cap is gone); missing max_tokens
-> 422; prompt + max_tokens past the context -> 400 with the typed message;
len(tokens) == len(logprobs) everywhere; the stop string is completed by the last token
(S4); compute_logprobs is complete, also for a prompt sharing a prefix with an earlier one (S9).
On a server whose sampler takes no stop strings, --stop-strings-refused checks for a 400 in place of the string stop.
"""
import argparse
import json
import os
import re
import sys
import time

import requests
from tinker import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from gates.drivers.sdk import SDKDriver  # noqa: E402

OUT = {"checks": [], "ran_to_the_end": False, "backend": None, "model_id": None}


def check(name, ok, detail=""):
    OUT["checks"].append({"name": name, "ok": bool(ok), "detail": detail})
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--rank", type=int, default=32)
    ap.add_argument("--out", required=True)
    ap.add_argument("--stop-strings-refused", action="store_true", help="the sampler answers a stop string with a 400")
    a = ap.parse_args()

    drv = SDKDriver()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.base_model)
    prompt_ids = tok.encode("The quick brown fox jumps over the lazy dog because", add_special_tokens=True)
    prompt = types.ModelInput.from_ints(prompt_ids)

    t0 = time.time()
    tc = drv.create_training_client(a.base_model, rank=a.rank)
    OUT["model_id"] = tc.model_id
    OUT["backend"] = requests.get(drv.base_url + "/health", timeout=10).json()
    print(f"model {tc.model_id} booted in {time.time() - t0:.0f}s", flush=True)
    try:
        sc = tc.save_weights_and_get_sampling_client().result()

        def sample(on=prompt, **kw):
            return sc.sample(prompt=on, num_samples=1, sampling_params=types.SamplingParams(**kw)).result()

        # (i) token stop is the last token
        free = sample(max_tokens=16, seed=42, temperature=0.0)  # greedy: reproducible on every engine
        f = free.sequences[0]
        check("len(tokens)==len(logprobs) free", len(f.tokens) == len(f.logprobs), f"{len(f.tokens)} tokens, stop={f.stop_reason}")
        if len(f.tokens) >= 6:
            stop_id = f.tokens[4]
            st = sample(max_tokens=64, seed=42, temperature=0.0, stop=[stop_id]).sequences[0]
            check("token stop: last token is stop id", st.tokens and st.tokens[-1] == stop_id and st.stop_reason == "stop",
                  f"len={len(st.tokens)} last={st.tokens[-1] if st.tokens else None} stop_id={stop_id} stop_reason={st.stop_reason}")
            # the stop id can also come before index 4: a correct engine stops at its first occurrence
            check("token stop: greedy prefix matches free sample", st.tokens == f.tokens[:f.tokens.index(stop_id) + 1],
                  f"{st.tokens[:6]} vs {f.tokens[:6]}")
            check("len(tokens)==len(logprobs) stopped", len(st.tokens) == len(st.logprobs))
        else:
            check("token stop", False, f"free sample too short ({len(f.tokens)}) to pick a stop id")

        # (ii) string stop is included in the output
        base = sample(max_tokens=40, seed=7, temperature=0.0).sequences[0]
        text = tok.decode(base.tokens)
        mid = len(text) // 2
        ss = text[mid:mid + 5]
        if a.stop_strings_refused:
            try:
                sample(max_tokens=40, seed=7, temperature=0.0, stop=["."])
                check("string stop -> 400", False, "request accepted")
            except Exception as e:  # noqa: BLE001
                check("string stop -> 400", "400" in str(e) and "stop sequences" in str(e), str(e)[:220])
        elif ss.strip() and ss in text:
            sst = sample(max_tokens=40, seed=7, temperature=0.0, stop=[ss]).sequences[0]
            dec = tok.decode(sst.tokens)
            check("string stop: stop_reason", sst.stop_reason == "stop", f"stop_reason={sst.stop_reason} stop={ss!r}")
            check("string stop: string present in decoded output", ss in dec, f"tail={dec[-60:]!r}")
            check("string stop: shorter or equal", len(sst.tokens) <= len(base.tokens), f"{len(sst.tokens)} <= {len(base.tokens)}")
            check("len(tokens)==len(logprobs) string-stopped", len(sst.tokens) == len(sst.logprobs))
            # S4 token boundary: the stop string is completed by the last token, never earlier
            before = tok.decode(sst.tokens[:-1])
            check("string stop: completed by the last token", ss not in before and ss in dec,
                  f"in decode(tokens[:-1])={ss in before} in decode(tokens)={ss in dec}")
        else:
            check("string stop", False, f"no usable substring in {text!r}")

        # (ii-a) stop=[] turns EOS off: the SDK's empty list runs a sample to max_tokens. A short chat reply ends at
        # EOS by default, so the default sample shows the check can tell the two apart.
        if tok.chat_template is None:
            check("stop=[]: runs to max_tokens past EOS", False, "the tokenizer has no chat template to end a reply at EOS")
        else:
            chat = types.ModelInput.from_ints(list(tok.apply_chat_template(
                [{"role": "user", "content": "Say hi."}], add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]))
            ended = sample(on=chat, max_tokens=64, seed=5, temperature=0.0).sequences[0]
            if ended.stop_reason == "stop" and len(ended.tokens) < 64:
                run_on = sample(on=chat, max_tokens=64, seed=5, temperature=0.0, stop=[]).sequences[0]
                check("stop=[]: runs to max_tokens past EOS", len(run_on.tokens) == 64 and run_on.stop_reason == "length",
                      f"len={len(run_on.tokens)} stop={run_on.stop_reason}; by default {len(ended.tokens)} tokens, stop={ended.stop_reason}")
                check("len(tokens)==len(logprobs) stop=[]", len(run_on.tokens) == len(run_on.logprobs))
            else:
                check("stop=[]: runs to max_tokens past EOS", False,
                      f"the default reply did not end at EOS ({len(ended.tokens)} tokens, stop={ended.stop_reason}), so the check cannot tell")

        # (ii-b) S9: compute_logprobs is complete for a prompt that shares its prefix with
        # an earlier compute_logprobs (prefix cache must not swallow the scored positions)
        lp1 = sc.compute_logprobs(types.ModelInput.from_ints(prompt_ids)).result()
        ext_ids = prompt_ids + list(f.tokens[:8])
        lp2 = sc.compute_logprobs(types.ModelInput.from_ints(ext_ids)).result()
        complete = lambda lp, n: len(lp) == n and lp[0] is None and all(isinstance(x, float) for x in lp[1:])  # noqa: E731
        check("compute_logprobs: N entries, first None, rest floats", complete(lp1, len(prompt_ids)),
              f"len={len(lp1)} N={len(prompt_ids)} none_at={[i for i, x in enumerate(lp1) if x is None]}")
        check("compute_logprobs shared prefix: second call complete", complete(lp2, len(ext_ids)),
              f"len={len(lp2)} N={len(ext_ids)} none_at={[i for i, x in enumerate(lp2) if x is None]}")
        if complete(lp1, len(prompt_ids)) and complete(lp2, len(ext_ids)):
            OUT["shared_prefix_max_abs_diff"] = max(abs(x - y) for x, y in zip(lp1[1:], lp2[1:len(lp1)]))

        # (iii) max_tokens above the old cap is accepted
        try:
            big = sample(max_tokens=8192, seed=3, temperature=1.0, stop=[stop_id] if len(f.tokens) >= 6 else None).sequences[0]
            check("max_tokens=8192 accepted", True, f"returned {len(big.tokens)} tokens, stop={big.stop_reason}")
            check("len(tokens)==len(logprobs) big", len(big.tokens) == len(big.logprobs))
        except Exception as e:  # noqa: BLE001
            check("max_tokens=8192 accepted", False, str(e)[:200])

        # (iv) missing max_tokens -> 422 at the request model (raw HTTP)
        body = {"sampling_session_id": sc._sampling_session_id, "seq_id": 990001, "num_samples": 1,
                "prompt": {"chunks": [{"type": "encoded_text", "tokens": prompt_ids}]},
                "sampling_params": {"temperature": 1.0}}
        r = requests.post(drv.base_url + "/api/v1/asample", json=body, headers={"X-API-Key": drv.api_key}, timeout=30)
        check("missing max_tokens -> 422", r.status_code == 422 and "max_tokens" in r.text, f"http={r.status_code}")

        # (v) prompt + max_tokens over the context -> 400 with the typed message
        try:
            sample(max_tokens=10_000_000, seed=1, temperature=1.0)
            check("over-context -> 400", False, "request accepted")
        except Exception as e:  # noqa: BLE001
            msg = str(e)
            m = re.search(r"prompt_len (\d+) \+ max_tokens (\d+) = (\d+) exceeds the model context (\d+)", msg)
            check("over-context -> 400 with typed message", "400" in msg and m is not None, msg[:220])
            if m:
                OUT["context_length"] = int(m.group(4))
                ctx = int(m.group(4))
                # exactly one over the limit is also rejected; exactly at the limit is accepted
                try:
                    sample(max_tokens=ctx - len(prompt_ids) + 1, seed=1, temperature=1.0)
                    check("context+1 -> 400", False, "accepted")
                except Exception as e2:  # noqa: BLE001
                    check("context+1 -> 400", "400" in str(e2), str(e2)[:120])
                fit = sample(max_tokens=ctx - len(prompt_ids), seed=1, temperature=1.0,
                             stop=[stop_id] if len(f.tokens) >= 6 else None).sequences[0]
                check("context-exact fit accepted", True, f"returned {len(fit.tokens)} tokens, stop={fit.stop_reason}")
        OUT["ran_to_the_end"] = True
    finally:
        ok = drv.delete_model(tc.model_id)
        OUT["deleted"] = ok
        print(f"delete_model {tc.model_id}: {ok}", flush=True)
        OUT["all_ok"] = OUT["ran_to_the_end"] and all(c["ok"] for c in OUT["checks"])
        with open(a.out, "w") as fh:
            json.dump(OUT, fh, indent=2)
        print(f"ALL_OK={OUT['all_ok']} -> {a.out}", flush=True)
    sys.exit(0 if OUT["all_ok"] else 1)


if __name__ == "__main__":
    main()
