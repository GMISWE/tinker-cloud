"""Native emitters: a TrainIR Program, with the profile and the assets of its
lift, -> a framework's native config. The reverse direction of a front-end.

An emitter reads the front-end's table from the program back to the config:
the program decides the knobs it holds, the profile gives the execution knobs,
and a program the framework cannot express is refused (a weighted loss that
NLLLoss cannot compute, for one).
"""
