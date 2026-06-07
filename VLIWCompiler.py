from __future__ import annotations

from typing import List, Sequence

from core import CPUState, Instruction, IssueContext, Op, PipelineDesc, SuperscalarSimulator
from SuperScalarScheduler import SuperScalarScheduler


class VLIWCompiler:
    """
    Student file.

    Baseline strategy:
    - each source instruction is placed in slot 0 of a new bundle,
    - all other slots in that bundle are NOP.
    """
    # здесь slot это по сути конвейер
    # а bundle - длинная инструкция, в которой есть инструкции для всех 3х конвейеров, например [ADD | MUL | SUB]

    def compile(
        self,
        program: Sequence[Instruction],
        pipelines: Sequence[PipelineDesc],
    ) -> List[List[Instruction]]:
        width = len(pipelines)
        if not program:
            return []

        offline = SuperscalarSimulator(
            pipelines=pipelines,
            window_size=max(1, len(program)),
            max_cycles=max(1000, len(program) * 32),
        )
        fake_state = CPUState(regs=[0] * 16, mem={i: i * 5 for i in range(128)})
        result = offline.run(program=program, init=fake_state, scheduler=SuperScalarScheduler())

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
                # if event.pipeline != 0:
                #     continue
                if event.status != "issued":
                    continue
                if event.choice is None or event.choice < 0:
                    continue
                bundle[event.pipeline] = pc_to_instruction[event.choice] # инструкции раздаются всем, а не только нулевому
                last_real_issue = record.cycle
            bundles.append(bundle)

        if last_real_issue >= 0:
            bundles = bundles[: last_real_issue + 1]
        else:
            bundles = []
        
        return bundles
