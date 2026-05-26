from __future__ import annotations

from typing import List, Sequence

from core import CPUState, Instruction, IssueContext, Op, PipelineDesc, SuperscalarSimulator


class VLIWCompiler:
    """
    Student file.

    Baseline strategy:
    - each source instruction is placed in slot 0 of a new bundle,
    - all other slots in that bundle are NOP.
    """

    def compile(
        self,
        program: Sequence[Instruction],
        pipelines: Sequence[PipelineDesc],
    ) -> List[List[Instruction]]:
        width = len(pipelines)
        if not program:
            return []

        class _Slot0Scheduler:
            def decide(self, ctx: IssueContext):
                out = [None] * len(ctx.head_free)
                if ctx.window and ctx.head_free and ctx.head_free[0]:
                    out[0] = ctx.window[0].pc
                return out

        offline = SuperscalarSimulator(
            pipelines=pipelines,
            window_size=1,
            max_cycles=max(1000, len(program) * 32),
        )
        fake_state = CPUState(regs=[0] * 16, mem={i: i * 5 for i in range(128)})
        result = offline.run(program=program, init=fake_state, scheduler=_Slot0Scheduler())

        if not result.completed:
            raise RuntimeError(
                "Baseline VLIW compiler failed to schedule all instructions: "
                f"{result.stop_reason or 'unknown reason'}"
            )

        pc_to_instruction = {pc: ins for pc, ins in enumerate(program)}
        bundles: List[List[Instruction]] = []
        last_real_issue = -1

        for record in result.records:
            bundle = [Instruction(Op.NOP) for _ in range(width)]
            for event in record.issue_events:
                if event.pipeline != 0:
                    continue
                if event.status != "issued":
                    continue
                if event.choice is None or event.choice < 0:
                    continue
                bundle[0] = pc_to_instruction[event.choice]
                last_real_issue = record.cycle
            bundles.append(bundle)

        if last_real_issue >= 0:
            bundles = bundles[: last_real_issue + 1]
        else:
            bundles = []

        return bundles
