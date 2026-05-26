from __future__ import annotations

from typing import List, Optional

from core import IssueContext, Op


class SuperScalarScheduler:
    """
    Student file.

    Baseline strategy:
    - looks only at the first visible instruction in the window,
    - tries to put it into pipeline 0 only,
    - other pipelines stay idle.
    """

    def decide(self, ctx: IssueContext) -> List[Optional[int]]:
        decisions: List[Optional[int]] = [None] * len(ctx.head_free)

        if not ctx.window:
            for pid in range(len(decisions)):
                if ctx.head_free[pid]:
                    decisions[pid] = -1
            return decisions

        pc0 = ctx.window[0].pc
        ins0 = ctx.window[0].ins

        if ins0.op in (Op.LOAD, Op.STORE):
            if ctx.next_mem_pc is not None and pc0 != ctx.next_mem_pc:
                return decisions

        if ctx.head_free and ctx.head_free[0]:
            decisions[0] = pc0

        return decisions
