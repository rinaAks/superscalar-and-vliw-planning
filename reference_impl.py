from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Set

from core import (
    CPUState,
    Instruction,
    IssueContext,
    Op,
    PipelineCapability,
    PipelineDesc,
    SuperscalarSimulator,
    VLIWCompilerProtocol,
    instr_reads,
    instr_writes,
    needs_ex,
    needs_mem,
)


def _cap_supports(cap: PipelineCapability, ins: Instruction) -> bool:
    if ins.op == Op.NOP:
        return True
    if needs_ex(ins) and (not cap.has_ex or ins.op not in cap.ex_ops):
        return False
    if needs_mem(ins) and not cap.has_mem:
        return False
    return True


def _pipeline_specialization_score(cap: PipelineCapability, ins: Instruction) -> int:
    # Lower score is better.
    # Prefer keeping general ALU pipelines for ADD/SUB and map MUL/DIV to specialized units when possible.
    if not cap.has_ex and not cap.has_mem:
        return 100

    if ins.op in (Op.MUL, Op.DIV):
        # Fewer EX ops means more specialized, so better for MUL/DIV.
        return len(cap.ex_ops)

    if ins.op in (Op.ADD, Op.SUB):
        # Prefer broad ALU for scalar ops.
        return -len(cap.ex_ops)

    if ins.op in (Op.LOAD, Op.STORE):
        return 0 if cap.has_mem else 100

    return 0


class ReferenceSuperScalarScheduler:
    """
    Reference superscalar scheduler:
    - chooses multiple instructions per cycle from the visible window,
    - checks capabilities and conservative hazards,
    - respects memory ordering policy from simulator (next_mem_pc).
    """

    def decide(self, ctx: IssueContext) -> List[Optional[int]]:
        decisions: List[Optional[int]] = [None] * len(ctx.head_free)

        if not ctx.window:
            for pid, free in enumerate(ctx.head_free):
                if free:
                    decisions[pid] = -1
            return decisions

        free_pids = {pid for pid, free in enumerate(ctx.head_free) if free}
        selected_pcs: Set[int] = set()
        cycle_pending_writes: Set[int] = set()
        memory_taken = False

        for entry in ctx.window:
            if not free_pids:
                break
            pc = entry.pc
            ins = entry.ins

            if ins.op in (Op.LOAD, Op.STORE):
                if ctx.next_mem_pc is not None and pc != ctx.next_mem_pc:
                    continue
                if memory_taken:
                    continue

            reads = instr_reads(ins)
            writes = instr_writes(ins)

            # Do not bypass register dependencies with older visible instructions that
            # are still waiting in this cycle.
            blocked_by_older = False
            for older in ctx.window:
                if older.pc >= pc or older.pc in selected_pcs:
                    continue
                older_reads = instr_reads(older.ins)
                older_writes = instr_writes(older.ins)
                if (older_writes & reads) or (older_reads & writes) or (older_writes & writes):
                    blocked_by_older = True
                    break
            if blocked_by_older:
                continue

            if any(reg in ctx.pending_writes for reg in reads):
                continue
            if any(reg in ctx.pending_writes for reg in writes):
                continue
            if any(reg in cycle_pending_writes for reg in reads):
                continue
            if any(reg in cycle_pending_writes for reg in writes):
                continue

            candidates: List[int] = []
            for pid in sorted(free_pids):
                if _cap_supports(ctx.pipeline_caps[pid], ins):
                    candidates.append(pid)

            if not candidates:
                continue

            best_pid = min(
                candidates,
                key=lambda pid: (
                    _pipeline_specialization_score(ctx.pipeline_caps[pid], ins),
                    pid,
                ),
            )

            decisions[best_pid] = pc
            free_pids.remove(best_pid)
            selected_pcs.add(pc)
            cycle_pending_writes.update(writes)
            if ins.op in (Op.LOAD, Op.STORE):
                memory_taken = True

        # If there are free heads but nothing legal to issue this cycle, add NOP for visibility.
        for pid in sorted(free_pids):
            decisions[pid] = -1

        return decisions


class ReferenceVLIWCompiler(VLIWCompilerProtocol):
    """
    Reference VLIW compiler:
    - runs offline scheduling with full program visibility,
    - materializes one bundle per cycle,
    - preserves bubbles where required by dependencies/latency.
    """

    def compile(self, program: Sequence[Instruction], pipelines: Sequence[PipelineDesc]) -> List[List[Instruction]]:
        if not program:
            return []

        scheduler = ReferenceSuperScalarScheduler()
        sim = SuperscalarSimulator(pipelines=pipelines, window_size=max(1, len(program)), max_cycles=200000)
        fake_state = CPUState(regs=[0] * 16, mem={i: i * 3 for i in range(128)})
        result = sim.run(program=program, init=fake_state, scheduler=scheduler)

        if not result.completed:
            raise RuntimeError(
                "Reference VLIW compiler failed to finish offline scheduling: "
                f"{result.stop_reason or 'unknown reason'}"
            )

        width = len(pipelines)
        bundles: List[List[Instruction]] = []
        last_real_issue_cycle = -1

        pc_to_ins: Dict[int, Instruction] = {pc: ins for pc, ins in enumerate(program)}

        for record in result.records:
            bundle = [Instruction(Op.NOP) for _ in range(width)]
            saw_real_issue = False
            for event in record.issue_events:
                if event.status != "issued":
                    continue
                if event.choice is None or event.choice < 0:
                    continue
                bundle[event.pipeline] = pc_to_ins[event.choice]
                saw_real_issue = True
            bundles.append(bundle)
            if saw_real_issue:
                last_real_issue_cycle = record.cycle

        if last_real_issue_cycle >= 0:
            bundles = bundles[: last_real_issue_cycle + 1]
        else:
            bundles = []

        return bundles
