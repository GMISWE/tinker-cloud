"""lift: a compiler from a training framework's native config to a tinker program.

A front-end (frontends/) reads the config into a TrainIR Program (ir.py) and a
ledger that accounts for every knob. Passes (passes.py, run by pass_manager.py)
canonicalize the program or refuse it. Emitters lower it to the tinker surface
(emit.py) or back to a native config (emit_native/).
"""
