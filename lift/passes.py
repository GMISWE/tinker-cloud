"""The passes over a TrainIR Program, and the pipelines built from them.

loss-canonicalize refuses a loss whose grouping the engine's execution defines,
instead of normalizing the grouping away: such a loss changes with the
micro-batch size, and the refusal is how that defect is found.
loss-globalize-mean is the declared change of semantics that removes the
grouping; it runs only when a pipeline names it.
"""

from __future__ import annotations

from dataclasses import replace

from lift import ir
from lift.pass_manager import AnalysisManager, EquivalenceLevel, Outcome, require_name


def _attr_partition(denominator: ir.Node) -> ir.Partition | None:
    """The first execution-defined partition the denominator reads, if any."""
    for node in ir.walk(denominator):
        if isinstance(node, ir.Partition) and node.attr is not None:
            return node
    return None


class VerifyPass:
    name = "verify"
    level = EquivalenceLevel.E0

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome:
        errors = analyses.get("well-formedness", program)
        return Outcome.error(*errors) if errors else Outcome.unchanged()


class ScheduleCanonicalizePass:
    """A warmup of zero steps is its inner schedule."""

    name = "schedule-canonicalize"
    level = EquivalenceLevel.E0

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome:
        schedule = program.lr
        if isinstance(schedule, ir.WarmupLR) and schedule.warmup_steps == 0:
            return Outcome.changed(replace(program, lr=schedule.inner))
        return Outcome.unchanged()


class LossCanonicalizePass:
    """Mean and nested losses become one weighted sum over the tokens. Each
    rewrite needs the folded denominator or grouping to be the same however the
    engine groups the tokens; a loss that reads an execution-defined partition
    is refused, with the loss as witness."""

    name = "loss-canonicalize"
    level = EquivalenceLevel.E0

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome:
        loss = program.loss
        if isinstance(loss, ir.Hole) or (isinstance(loss, ir.Reduce) and loss.agg is ir.Agg.SUM):
            return Outcome.unchanged()
        if isinstance(loss, ir.Reduce):  # a mean over the tokens
            leaking = _attr_partition(loss.denom) if loss.denom else None
            if leaking is not None:
                return Outcome.refused(f"denominator depends on execution attribute '{leaking.attr}'", loss)
            weight = ir.ScaledWeight(loss.weight, loss.denom)  # type: ignore[arg-type]
            return Outcome.changed(replace(program, loss=replace(loss, agg=ir.Agg.SUM, denom=None, weight=weight)))
        if isinstance(loss, ir.Nested):
            return self._canonicalize_nested(program, loss)
        raise TypeError(f"loss is no Hole, Reduce or Nested: {type(loss).__name__}")

    def _canonicalize_nested(self, program: ir.Program, loss: ir.Nested) -> Outcome:
        if loss.part.attr is not None:
            return Outcome.refused(f"grouping depends on execution attribute '{loss.part.attr}'", loss)
        inner = loss.inner
        if not isinstance(inner, ir.Reduce) or not isinstance(inner.over, ir.CurGroup):
            return Outcome.refused("unsupported nesting shape", loss)

        weight: ir.Weight = inner.weight
        if inner.agg is ir.Agg.MEAN:
            if isinstance(inner.denom, ir.Count):
                weight = ir.GroupedWeight(weight, loss.part, ir.GroupDenominator.COUNT)
            elif isinstance(inner.denom, ir.WSum):
                weight = ir.GroupedWeight(weight, loss.part, ir.GroupDenominator.WSUM)
            else:
                return Outcome.refused("unsupported inner denominator", loss)
        if loss.agg is ir.Agg.MEAN:
            weight = ir.ScaledWeight(weight, ir.CountGroups(loss.part))
        weighted_sum = ir.Reduce(
            agg=ir.Agg.SUM, denom=None, over=ir.Tokens(), of=inner.of, weight=weight, loc=loss.loc
        )
        return Outcome.changed(replace(program, loss=weighted_sum))


class LossGlobalizeMeanPass:
    """A mean grouped by execution becomes the mean over all tokens. A declared
    change of semantics: it runs only where a pipeline names it, as a stage or
    as `policy=repair:loss-globalize-mean`."""

    name = "loss-globalize-mean"
    level = EquivalenceLevel.E2

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome:
        loss = program.loss
        if isinstance(loss, ir.Nested) and loss.part.attr is not None:
            inner = loss.inner
            if isinstance(inner, ir.Reduce):
                global_mean = ir.Reduce(
                    agg=ir.Agg.MEAN,
                    denom=ir.Count(ir.Tokens()),
                    over=ir.Tokens(),
                    of=inner.of,
                    weight=inner.weight,
                    loc=loss.loc,
                )
                return Outcome.changed(replace(program, loss=global_mean))
        if isinstance(loss, ir.Reduce) and loss.denom is not None:
            if _attr_partition(loss.denom) is not None:
                return Outcome.changed(replace(program, loss=replace(loss, denom=ir.Count(ir.Tokens()))))
        return Outcome.unchanged()


class ScheduleFoldWarmupPass:
    """A degenerate warmup (it starts near the full rate and lasts a few steps)
    becomes its inner schedule. E1: the first warmup_steps steps see a rate off
    by at most (1 - init_frac), relative. It folds only while
    warmup_steps * (1 - init_frac) / 2 is at most the stage's `tol` (default
    1e-4, in steps of full learning rate); a larger warmup stays."""

    name = "schedule-fold-warmup"
    level = EquivalenceLevel.E1

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome:
        schedule = program.lr
        tolerance = float(options.get("tol", 1e-4))
        if isinstance(schedule, ir.WarmupLR):
            missing_rate = schedule.warmup_steps * (1.0 - schedule.init_frac) / 2.0
            if 0 <= missing_rate <= tolerance:
                return Outcome.changed(replace(program, lr=schedule.inner))
        return Outcome.unchanged()


class RequirePass:
    """Runs one analysis, so the manager's cache holds its result. Changes nothing."""

    level = EquivalenceLevel.E0

    def __init__(self, analysis: str):
        self.name = require_name(analysis)
        self.analysis = analysis

    def run(self, program: ir.Program, analyses: AnalysisManager, options: dict) -> Outcome:
        analyses.get(self.analysis, program)
        return Outcome.unchanged()


def default_registry() -> dict:
    passes = [
        VerifyPass(),
        ScheduleCanonicalizePass(),
        ScheduleFoldWarmupPass(),
        LossCanonicalizePass(),
        LossGlobalizeMeanPass(),
        RequirePass("leaks"),
        RequirePass("hash"),
        RequirePass("holes"),
    ]
    return {pass_.name: pass_ for pass_ in passes}


DEFAULT_PIPELINE = "verify,schedule-canonicalize,loss-canonicalize,verify,require<hash>"
PERMISSIVE_PIPELINE = (
    "verify,schedule-canonicalize,loss-canonicalize<policy=repair:loss-globalize-mean>,verify,require<hash>"
)
LEDGER_PIPELINE = "verify,require<leaks>,require<hash>"
COLLAPSE_PIPELINE = "verify,schedule-canonicalize,schedule-fold-warmup,loss-canonicalize,verify,require<hash>"
