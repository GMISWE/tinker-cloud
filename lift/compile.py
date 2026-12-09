"""Compiler driver: front-end, then the TrainIR pipeline, then the lowering to
the tinker surface, gathered in one LiftBundle.

The bundle is what a certifier consumes: the final term, the emission (with
the texts it needs to run) and every report. A bundle whose emission was
refused, or still carries obligations, is a record of the compilation and not
a runnable program.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from lift import ir
from lift.emit import EMIT_PIPELINE, EmitResult, emit_registry
from lift.frontends.base import LiftResult
from lift.frontends.nemo_rl import elaborate_sft
from lift.pass_manager import CompilationReport, PassManager
from lift.passes import DEFAULT_PIPELINE, default_registry


@dataclass
class LiftBundle:
    lift: LiftResult
    program: ir.Program  # after the TrainIR pipeline
    emit: EmitResult | None  # None when the lowering refused or did not run
    reports: dict[str, CompilationReport]  # "ir", and "emit" when the lowering ran

    @property
    def runnable(self) -> bool:
        return self.emit is not None and self.emit.runnable


def compile_sft(
    path: str,
    ir_pipeline: str = DEFAULT_PIPELINE,
    emit_pipeline: str = EMIT_PIPELINE,
) -> LiftBundle:
    lifted = elaborate_sft(path)
    program, ir_report = PassManager(ir_pipeline, default_registry()).run(lifted.program, source=path)
    assert isinstance(program, ir.Program)
    reports = {"ir": ir_report}
    emission: EmitResult | None = None
    if not ir_report.stopped:
        lowered, emit_report = PassManager(emit_pipeline, emit_registry()).run(program, source=path)
        reports["emit"] = emit_report
        if isinstance(lowered, EmitResult):
            dataset_spec = dict(lowered.dataset_spec)
            template_text = lifted.assets.get(dataset_spec.get("renderer", ""))
            if template_text is not None:
                # the digest in "renderer" stays the identity; the text is what a run executes
                dataset_spec["template_text"] = template_text
            emission = replace(lowered, dataset_spec=dataset_spec, profile=dict(lifted.profile))
    return LiftBundle(lift=lifted, program=program, emit=emission, reports=reports)
