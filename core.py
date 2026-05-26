from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto
from pathlib import Path
from typing import Callable, Dict, List, Optional, Protocol, Sequence, Set, Tuple
import re


class Op(Enum):
    NOP = auto()
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    LOAD = auto()
    STORE = auto()


@dataclass(frozen=True)
class Instruction:
    op: Op
    rd: Optional[int] = None
    rs1: Optional[int] = None
    rs2: Optional[int] = None
    imm: int = 0
    addr: Optional[int] = None

    def __str__(self) -> str:
        if self.op == Op.NOP:
            return "NOP"
        if self.op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV):
            return f"{self.op.name} r{self.rd}, r{self.rs1}, r{self.rs2}"
        if self.op == Op.LOAD:
            return f"LOAD r{self.rd}, [{self.addr}]"
        if self.op == Op.STORE:
            return f"STORE [{self.addr}], r{self.rs1}"
        return self.op.name


@dataclass
class CPUState:
    regs: List[int]
    mem: Dict[int, int]

    def copy(self) -> "CPUState":
        return CPUState(self.regs[:], dict(self.mem))


def default_state(num_regs: int = 8, mem_size: int = 64) -> CPUState:
    return CPUState(regs=[0] * num_regs, mem={i: i * 10 for i in range(mem_size)})


def instr_reads(ins: Instruction) -> Set[int]:
    if ins.op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV):
        return {ins.rs1, ins.rs2}
    if ins.op == Op.STORE:
        return {ins.rs1}
    return set()


def instr_writes(ins: Instruction) -> Set[int]:
    if ins.op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.LOAD):
        return {ins.rd}
    return set()


def needs_ex(ins: Instruction) -> bool:
    return ins.op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV)


def needs_mem(ins: Instruction) -> bool:
    return ins.op in (Op.LOAD, Op.STORE)


def exec_one(ins: Instruction, st: CPUState) -> None:
    r = st.regs
    m = st.mem

    if ins.op == Op.NOP:
        return
    if ins.op == Op.ADD:
        r[ins.rd] = r[ins.rs1] + r[ins.rs2]
    elif ins.op == Op.SUB:
        r[ins.rd] = r[ins.rs1] - r[ins.rs2]
    elif ins.op == Op.MUL:
        r[ins.rd] = r[ins.rs1] * r[ins.rs2]
    elif ins.op == Op.DIV:
        denom = r[ins.rs2]
        r[ins.rd] = 0 if denom == 0 else (r[ins.rs1] // denom)
    elif ins.op == Op.LOAD:
        r[ins.rd] = m.get(ins.addr, 0)
    elif ins.op == Op.STORE:
        m[ins.addr] = r[ins.rs1]
    else:
        raise ValueError(f"Unknown op: {ins.op}")


def run_sequential(program: Sequence[Instruction], init: CPUState) -> CPUState:
    st = init.copy()
    for ins in program:
        exec_one(ins, st)
    return st


class StageType(Enum):
    EX = auto()
    MEM = auto()
    WB = auto()


@dataclass(frozen=True)
class EXUnit:
    supported_ops: Set[Op]
    latency_by_op: Dict[Op, int]


@dataclass(frozen=True)
class PipelineDesc:
    stages: List[StageType]
    ex_unit: Optional[EXUnit] = None


@dataclass(frozen=True)
class PipelineCapability:
    has_ex: bool
    has_mem: bool
    ex_ops: Set[Op]


@dataclass
class MicroOp:
    ins: Instruction
    pc: int
    ex_remaining: int = 0
    result: Optional[int] = None
    mem_value: Optional[int] = None


@dataclass
class Pipeline:
    desc: PipelineDesc
    slots: List[Optional[MicroOp]]

    @classmethod
    def from_desc(cls, desc: PipelineDesc) -> "Pipeline":
        if not desc.stages or desc.stages[-1] != StageType.WB:
            raise ValueError("Each pipeline must end with WB stage")
        return cls(desc=desc, slots=[None for _ in desc.stages])

    def head_free(self) -> bool:
        return self.slots[0] is None

    def busy(self) -> bool:
        return any(slot is not None for slot in self.slots)


@dataclass(frozen=True)
class WindowEntry:
    pc: int
    ins: Instruction


@dataclass(frozen=True)
class IssueContext:
    cycle: int
    window: List[WindowEntry]
    head_free: List[bool]
    pending_writes: Set[int]
    next_mem_pc: Optional[int]
    pipeline_caps: List[PipelineCapability]


class SchedulerProtocol(Protocol):
    def decide(self, ctx: IssueContext) -> List[Optional[int]]:
        ...


class VLIWCompilerProtocol(Protocol):
    def compile(self, program: Sequence[Instruction], pipelines: Sequence[PipelineDesc]) -> List[List[Instruction]]:
        ...


@dataclass(frozen=True)
class Conflict:
    cycle: int
    pipeline: int
    reason: str
    pc: Optional[int] = None


@dataclass(frozen=True)
class IssueEvent:
    pipeline: int
    choice: Optional[int]
    status: str
    detail: str


@dataclass(frozen=True)
class CommitEvent:
    pipeline: int
    pc: int
    ins: Instruction


@dataclass
class CycleRecord:
    cycle: int
    stage_labels: List[List[Optional[str]]]
    issue_events: List[IssueEvent]
    commits: List[CommitEvent]
    conflicts: List[Conflict]
    pending_writes: Set[int]
    regs: List[int]
    mem: Dict[int, int]


@dataclass(frozen=True)
class SimulationMetrics:
    cycles: int
    retired_instructions: int
    throughput: float
    avg_latency: float
    max_latency: int
    stall_cycles: int
    conflicts: int


@dataclass
class SimulationResult:
    final_state: CPUState
    records: List[CycleRecord]
    conflicts: List[Conflict]
    issue_cycles: Dict[int, int]
    commit_cycles: Dict[int, int]
    cycles: int
    retired_instructions: int
    stall_cycles: int
    completed: bool
    stop_reason: Optional[str]

    def metrics(self) -> SimulationMetrics:
        latencies: List[int] = []
        for pc, issue_cycle in self.issue_cycles.items():
            commit_cycle = self.commit_cycles.get(pc)
            if commit_cycle is not None:
                latencies.append(commit_cycle - issue_cycle + 1)
        avg_latency = (sum(latencies) / len(latencies)) if latencies else 0.0
        max_latency = max(latencies) if latencies else 0
        throughput = (self.retired_instructions / self.cycles) if self.cycles > 0 else 0.0
        return SimulationMetrics(
            cycles=self.cycles,
            retired_instructions=self.retired_instructions,
            throughput=throughput,
            avg_latency=avg_latency,
            max_latency=max_latency,
            stall_cycles=self.stall_cycles,
            conflicts=len(self.conflicts),
        )


def pipeline_capability(desc: PipelineDesc) -> PipelineCapability:
    ex_ops: Set[Op] = set()
    if desc.ex_unit is not None:
        ex_ops = set(desc.ex_unit.supported_ops)
    return PipelineCapability(
        has_ex=StageType.EX in desc.stages,
        has_mem=StageType.MEM in desc.stages,
        ex_ops=ex_ops,
    )


def pipeline_can_accept(desc: PipelineDesc, ins: Instruction) -> bool:
    if ins.op == Op.NOP:
        return True
    if needs_ex(ins):
        if StageType.EX not in desc.stages:
            return False
        if desc.ex_unit is None or ins.op not in desc.ex_unit.supported_ops:
            return False
    if needs_mem(ins) and StageType.MEM not in desc.stages:
        return False
    return True


class SuperscalarSimulator:
    def __init__(self, pipelines: Sequence[PipelineDesc], window_size: int = 12, max_cycles: int = 50000):
        self.window_size = window_size
        self.max_cycles = max_cycles
        self.pipes: List[Pipeline] = [Pipeline.from_desc(d) for d in pipelines]
        self.pipe_caps = [pipeline_capability(d) for d in pipelines]

    def run(self, program: Sequence[Instruction], init: CPUState, scheduler: SchedulerProtocol) -> SimulationResult:
        state = init.copy()
        pending_writes: Set[int] = set()

        issued: Set[int] = set()
        committed: Set[int] = set()
        issue_cycles: Dict[int, int] = {}
        commit_cycles: Dict[int, int] = {}

        records: List[CycleRecord] = []
        all_conflicts: List[Conflict] = []
        stall_cycles = 0
        stop_reason: Optional[str] = None

        cycle = 0
        stagnant_cycles = 0

        while len(committed) < len(program):
            if cycle >= self.max_cycles:
                stop_reason = f"Max cycles exceeded ({self.max_cycles})"
                all_conflicts.append(Conflict(cycle=cycle, pipeline=-1, reason=stop_reason, pc=None))
                break

            commits = self._advance_and_execute(state, committed, pending_writes, commit_cycles, cycle)

            window = self._build_window(program, issued)
            next_mem_pc = self._earliest_mem_not_issued(program, issued)

            ctx = IssueContext(
                cycle=cycle,
                window=window,
                head_free=[p.head_free() for p in self.pipes],
                pending_writes=set(pending_writes),
                next_mem_pc=next_mem_pc,
                pipeline_caps=self.pipe_caps,
            )

            decisions: List[Optional[int]]
            try:
                decisions = scheduler.decide(ctx)
            except Exception as exc:  # noqa: BLE001
                decisions = [None] * len(self.pipes)
                all_conflicts.append(
                    Conflict(cycle=cycle, pipeline=-1, reason=f"Scheduler exception: {exc}", pc=None)
                )

            issue_events, cycle_conflicts, issued_now = self._apply_scheduler_choices(
                cycle=cycle,
                decisions=decisions,
                ctx=ctx,
                program=program,
                issued=issued,
                pending_writes=pending_writes,
                issue_cycles=issue_cycles,
            )
            all_conflicts.extend(cycle_conflicts)

            if not issued_now and not commits:
                stall_cycles += 1
            if not issued_now and not commits and not any(p.busy() for p in self.pipes) and window:
                stagnant_cycles += 1
            else:
                stagnant_cycles = 0

            if stagnant_cycles > 8:
                stop_reason = "Scheduler made no progress with empty pipelines"
                all_conflicts.append(Conflict(cycle=cycle, pipeline=-1, reason=stop_reason, pc=None))
                stage_labels = self._snapshot_labels()
                records.append(
                    CycleRecord(
                        cycle=cycle,
                        stage_labels=stage_labels,
                        issue_events=issue_events,
                        commits=commits,
                        conflicts=cycle_conflicts,
                        pending_writes=set(pending_writes),
                        regs=state.regs[:],
                        mem=dict(state.mem),
                    )
                )
                break

            stage_labels = self._snapshot_labels()
            records.append(
                CycleRecord(
                    cycle=cycle,
                    stage_labels=stage_labels,
                    issue_events=issue_events,
                    commits=commits,
                    conflicts=cycle_conflicts,
                    pending_writes=set(pending_writes),
                    regs=state.regs[:],
                    mem=dict(state.mem),
                )
            )
            cycle += 1

        completed = len(committed) == len(program)
        return SimulationResult(
            final_state=state,
            records=records,
            conflicts=all_conflicts,
            issue_cycles=issue_cycles,
            commit_cycles=commit_cycles,
            cycles=cycle,
            retired_instructions=len(committed),
            stall_cycles=stall_cycles,
            completed=completed,
            stop_reason=stop_reason,
        )

    def _build_window(self, program: Sequence[Instruction], issued: Set[int]) -> List[WindowEntry]:
        start = 0
        while start < len(program) and start in issued:
            start += 1

        window: List[WindowEntry] = []
        pc = start
        while pc < len(program) and len(window) < self.window_size:
            if pc not in issued:
                window.append(WindowEntry(pc=pc, ins=program[pc]))
            pc += 1
        return window

    @staticmethod
    def _earliest_mem_not_issued(program: Sequence[Instruction], issued: Set[int]) -> Optional[int]:
        for pc, ins in enumerate(program):
            if pc in issued:
                continue
            if ins.op in (Op.LOAD, Op.STORE):
                return pc
        return None

    def _apply_scheduler_choices(
        self,
        cycle: int,
        decisions: List[Optional[int]],
        ctx: IssueContext,
        program: Sequence[Instruction],
        issued: Set[int],
        pending_writes: Set[int],
        issue_cycles: Dict[int, int],
    ) -> Tuple[List[IssueEvent], List[Conflict], bool]:
        issue_events: List[IssueEvent] = []
        conflicts: List[Conflict] = []
        issued_any = False

        if len(decisions) != len(self.pipes):
            conflicts.append(
                Conflict(
                    cycle=cycle,
                    pipeline=-1,
                    reason=(
                        f"Scheduler returned {len(decisions)} decisions for {len(self.pipes)} pipelines"
                    ),
                )
            )
        decisions = (decisions + [None] * len(self.pipes))[: len(self.pipes)]

        window_by_pc = {entry.pc: entry.ins for entry in ctx.window}
        chosen_this_cycle: Set[int] = set()

        for pid, choice in enumerate(decisions):
            pipe = self.pipes[pid]

            if choice is None:
                issue_events.append(IssueEvent(pid, None, "idle", "No issue"))
                continue

            if choice == -1:
                if not pipe.head_free():
                    reason = "NOP requested but pipeline head is busy"
                    conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason))
                    issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                    continue
                self._inject_uop(pid, MicroOp(ins=Instruction(Op.NOP), pc=-1))
                issue_events.append(IssueEvent(pid, choice, "issued", "NOP"))
                issued_any = True
                continue

            if not isinstance(choice, int):
                reason = f"Illegal scheduler choice type: {type(choice).__name__}"
                conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason))
                issue_events.append(IssueEvent(pid, None, "rejected", reason))
                continue

            ins = window_by_pc.get(choice)
            if ins is None:
                reason = f"pc={choice} not visible in scheduling window"
                conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                continue

            if choice in chosen_this_cycle:
                reason = f"pc={choice} selected by multiple pipelines in one cycle"
                conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                continue

            # Conservative ordering against older instructions still waiting in the window.
            # This prevents bypassing RAW/WAR/WAW dependencies when instructions are reordered.
            older_waiting = [
                entry
                for entry in ctx.window
                if entry.pc < choice and entry.pc not in issued and entry.pc not in chosen_this_cycle
            ]
            reads = instr_reads(ins)
            writes = instr_writes(ins)
            bypassed = False
            for older in older_waiting:
                older_reads = instr_reads(older.ins)
                older_writes = instr_writes(older.ins)

                if older_writes & reads:
                    reason = (
                        f"Bypassed older RAW dependency on pc={older.pc}, "
                        f"regs={sorted(older_writes & reads)}"
                    )
                    conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                    issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                    bypassed = True
                    break

                if older_reads & writes:
                    reason = (
                        f"Bypassed older WAR dependency on pc={older.pc}, "
                        f"regs={sorted(older_reads & writes)}"
                    )
                    conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                    issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                    bypassed = True
                    break

                if older_writes & writes:
                    reason = (
                        f"Bypassed older WAW dependency on pc={older.pc}, "
                        f"regs={sorted(older_writes & writes)}"
                    )
                    conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                    issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                    bypassed = True
                    break

            if bypassed:
                continue

            if not pipe.head_free():
                reason = "Pipeline head is busy"
                conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                continue

            if not pipeline_can_accept(pipe.desc, ins):
                reason = "Instruction is not supported by selected pipeline"
                conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                continue

            if any(reg in pending_writes for reg in reads):
                reason = f"RAW hazard, waiting for registers: {sorted(reg for reg in reads if reg in pending_writes)}"
                conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                continue

            if any(reg in pending_writes for reg in writes):
                reason = f"WAW hazard, registers already pending: {sorted(reg for reg in writes if reg in pending_writes)}"
                conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                continue

            if ins.op in (Op.LOAD, Op.STORE):
                if ctx.next_mem_pc is not None and choice != ctx.next_mem_pc:
                    reason = f"Memory ordering violation, expected pc={ctx.next_mem_pc}"
                    conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=choice))
                    issue_events.append(IssueEvent(pid, choice, "rejected", reason))
                    continue

            issued.add(choice)
            chosen_this_cycle.add(choice)
            for reg in writes:
                pending_writes.add(reg)
            issue_cycles[choice] = cycle
            self._inject_uop(pid, MicroOp(ins=ins, pc=choice))
            issue_events.append(IssueEvent(pid, choice, "issued", str(ins)))
            issued_any = True

        return issue_events, conflicts, issued_any

    def _inject_uop(self, pipeline_id: int, uop: MicroOp) -> None:
        pipe = self.pipes[pipeline_id]
        if not pipe.head_free():
            raise RuntimeError("Internal error: issue attempted into busy head")
        if StageType.EX in pipe.desc.stages and uop.ins.op != Op.NOP and needs_ex(uop.ins):
            ex = pipe.desc.ex_unit
            if ex is None:
                raise RuntimeError("Internal error: EX stage without EX unit")
            uop.ex_remaining = ex.latency_by_op.get(uop.ins.op, 1)
        pipe.slots[0] = uop

    def _advance_and_execute(
        self,
        state: CPUState,
        committed: Set[int],
        pending_writes: Set[int],
        commit_cycles: Dict[int, int],
        cycle: int,
    ) -> List[CommitEvent]:
        commits: List[CommitEvent] = []

        for pid, pipe in enumerate(self.pipes):
            stages = pipe.desc.stages

            for sid, stage in enumerate(stages):
                uop = pipe.slots[sid]
                if uop is None or uop.ins.op == Op.NOP:
                    continue

                if stage == StageType.EX:
                    if uop.ex_remaining > 0:
                        uop.ex_remaining -= 1
                    if uop.ex_remaining == 0 and uop.result is None and needs_ex(uop.ins):
                        r = state.regs
                        ins = uop.ins
                        if ins.op == Op.ADD:
                            uop.result = r[ins.rs1] + r[ins.rs2]
                        elif ins.op == Op.SUB:
                            uop.result = r[ins.rs1] - r[ins.rs2]
                        elif ins.op == Op.MUL:
                            uop.result = r[ins.rs1] * r[ins.rs2]
                        elif ins.op == Op.DIV:
                            denom = r[ins.rs2]
                            uop.result = 0 if denom == 0 else (r[ins.rs1] // denom)

                elif stage == StageType.MEM:
                    ins = uop.ins
                    if ins.op == Op.LOAD and uop.mem_value is None:
                        uop.mem_value = state.mem.get(ins.addr, 0)
                    elif ins.op == Op.STORE:
                        state.mem[ins.addr] = state.regs[ins.rs1]

            for sid in range(len(stages) - 1, -1, -1):
                uop = pipe.slots[sid]
                if uop is None:
                    continue

                stage = stages[sid]
                if stage == StageType.WB:
                    if uop.ins.op != Op.NOP and uop.pc >= 0:
                        self._commit_uop(uop, state, committed, pending_writes)
                        commit_cycles[uop.pc] = cycle
                        commits.append(CommitEvent(pipeline=pid, pc=uop.pc, ins=uop.ins))
                    pipe.slots[sid] = None
                    continue

                if sid + 1 < len(stages) and pipe.slots[sid + 1] is None:
                    if stage == StageType.EX and needs_ex(uop.ins) and uop.ex_remaining > 0:
                        continue
                    pipe.slots[sid + 1] = uop
                    pipe.slots[sid] = None

        return commits

    @staticmethod
    def _commit_uop(
        uop: MicroOp,
        state: CPUState,
        committed: Set[int],
        pending_writes: Set[int],
    ) -> None:
        ins = uop.ins
        if ins.op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV):
            state.regs[ins.rd] = int(uop.result if uop.result is not None else 0)
            pending_writes.discard(ins.rd)
        elif ins.op == Op.LOAD:
            state.regs[ins.rd] = int(uop.mem_value if uop.mem_value is not None else 0)
            pending_writes.discard(ins.rd)
        elif ins.op == Op.STORE:
            pass
        committed.add(uop.pc)

    def _snapshot_labels(self) -> List[List[Optional[str]]]:
        labels: List[List[Optional[str]]] = []
        for pipe in self.pipes:
            row: List[Optional[str]] = []
            for slot in pipe.slots:
                if slot is None:
                    row.append(None)
                elif slot.ins.op == Op.NOP:
                    row.append("NOP")
                else:
                    row.append(f"{slot.pc}:{slot.ins.op.name}")
            labels.append(row)
        return labels


class VLIWSimulator:
    def __init__(self, pipelines: Sequence[PipelineDesc], max_cycles: int = 50000):
        self.pipes = [Pipeline.from_desc(d) for d in pipelines]
        self.max_cycles = max_cycles

    def run(
        self,
        bundles: Sequence[Sequence[Instruction]],
        init: CPUState,
        expected_instruction_count: Optional[int] = None,
    ) -> SimulationResult:
        state = init.copy()
        pending_writes: Set[int] = set()
        issue_cycles: Dict[int, int] = {}
        commit_cycles: Dict[int, int] = {}
        committed: Set[int] = set()

        records: List[CycleRecord] = []
        all_conflicts: List[Conflict] = []

        cycle = 0
        next_pc = 0
        stall_cycles = 0
        stop_reason: Optional[str] = None

        non_nop_count = sum(1 for bundle in bundles for ins in bundle if ins.op != Op.NOP)
        if expected_instruction_count is not None and non_nop_count != expected_instruction_count:
            all_conflicts.append(
                Conflict(
                    cycle=0,
                    pipeline=-1,
                    reason=(
                        "Compiled bundle stream has "
                        f"{non_nop_count} non-NOP instructions, expected {expected_instruction_count}"
                    ),
                )
            )

        max_cycles = max(self.max_cycles, len(bundles) + 8)

        while True:
            if cycle >= max_cycles:
                stop_reason = f"Max cycles exceeded ({max_cycles})"
                all_conflicts.append(Conflict(cycle=cycle, pipeline=-1, reason=stop_reason))
                break

            commits = self._advance_and_execute(state, committed, pending_writes, commit_cycles, cycle)

            issue_events: List[IssueEvent] = []
            cycle_conflicts: List[Conflict] = []
            issued_any = False

            if cycle < len(bundles):
                bundle = list(bundles[cycle])
                if len(bundle) != len(self.pipes):
                    cycle_conflicts.append(
                        Conflict(
                            cycle=cycle,
                            pipeline=-1,
                            reason=(
                                f"Bundle width {len(bundle)} does not match number of pipelines {len(self.pipes)}"
                            ),
                        )
                    )
                bundle = (bundle + [Instruction(Op.NOP) for _ in range(len(self.pipes))])[: len(self.pipes)]

                for pid, ins in enumerate(bundle):
                    pipe = self.pipes[pid]
                    if ins.op == Op.NOP:
                        if pipe.head_free():
                            self._inject_uop(pid, MicroOp(ins=ins, pc=-1))
                            issue_events.append(IssueEvent(pid, -1, "issued", "NOP"))
                            issued_any = True
                        else:
                            issue_events.append(IssueEvent(pid, -1, "idle", "NOP while head busy"))
                        continue

                    if not pipe.head_free():
                        reason = "Pipeline head is busy for fixed VLIW slot"
                        cycle_conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason))
                        issue_events.append(IssueEvent(pid, None, "rejected", reason))
                        continue

                    if not pipeline_can_accept(pipe.desc, ins):
                        reason = "Instruction is not supported by selected pipeline"
                        cycle_conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=next_pc))
                        issue_events.append(IssueEvent(pid, None, "rejected", reason))
                        continue

                    reads = instr_reads(ins)
                    if any(reg in pending_writes for reg in reads):
                        reason = f"RAW hazard in VLIW bundle: {sorted(reg for reg in reads if reg in pending_writes)}"
                        cycle_conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=next_pc))
                        issue_events.append(IssueEvent(pid, None, "rejected", reason))
                        continue

                    writes = instr_writes(ins)
                    if any(reg in pending_writes for reg in writes):
                        reason = f"WAW hazard in VLIW bundle: {sorted(reg for reg in writes if reg in pending_writes)}"
                        cycle_conflicts.append(Conflict(cycle=cycle, pipeline=pid, reason=reason, pc=next_pc))
                        issue_events.append(IssueEvent(pid, None, "rejected", reason))
                        continue

                    issue_cycles[next_pc] = cycle
                    for reg in writes:
                        pending_writes.add(reg)
                    self._inject_uop(pid, MicroOp(ins=ins, pc=next_pc))
                    issue_events.append(IssueEvent(pid, next_pc, "issued", str(ins)))
                    next_pc += 1
                    issued_any = True
            else:
                for pid in range(len(self.pipes)):
                    issue_events.append(IssueEvent(pid, None, "idle", "No bundle"))

            all_conflicts.extend(cycle_conflicts)

            if not commits and not issued_any:
                stall_cycles += 1

            stage_labels = self._snapshot_labels()
            records.append(
                CycleRecord(
                    cycle=cycle,
                    stage_labels=stage_labels,
                    issue_events=issue_events,
                    commits=commits,
                    conflicts=cycle_conflicts,
                    pending_writes=set(pending_writes),
                    regs=state.regs[:],
                    mem=dict(state.mem),
                )
            )

            cycle += 1

            no_more_bundles = cycle >= len(bundles)
            pipelines_empty = not any(pipe.busy() for pipe in self.pipes)
            if no_more_bundles and pipelines_empty:
                break

        completed = stop_reason is None
        return SimulationResult(
            final_state=state,
            records=records,
            conflicts=all_conflicts,
            issue_cycles=issue_cycles,
            commit_cycles=commit_cycles,
            cycles=cycle,
            retired_instructions=len(committed),
            stall_cycles=stall_cycles,
            completed=completed,
            stop_reason=stop_reason,
        )

    def _inject_uop(self, pipeline_id: int, uop: MicroOp) -> None:
        pipe = self.pipes[pipeline_id]
        if StageType.EX in pipe.desc.stages and uop.ins.op != Op.NOP and needs_ex(uop.ins):
            ex = pipe.desc.ex_unit
            if ex is None:
                raise RuntimeError("Internal error: EX stage without EX unit")
            uop.ex_remaining = ex.latency_by_op.get(uop.ins.op, 1)
        pipe.slots[0] = uop

    def _advance_and_execute(
        self,
        state: CPUState,
        committed: Set[int],
        pending_writes: Set[int],
        commit_cycles: Dict[int, int],
        cycle: int,
    ) -> List[CommitEvent]:
        commits: List[CommitEvent] = []

        for pid, pipe in enumerate(self.pipes):
            stages = pipe.desc.stages

            for sid, stage in enumerate(stages):
                uop = pipe.slots[sid]
                if uop is None or uop.ins.op == Op.NOP:
                    continue

                if stage == StageType.EX:
                    if uop.ex_remaining > 0:
                        uop.ex_remaining -= 1
                    if uop.ex_remaining == 0 and uop.result is None and needs_ex(uop.ins):
                        r = state.regs
                        ins = uop.ins
                        if ins.op == Op.ADD:
                            uop.result = r[ins.rs1] + r[ins.rs2]
                        elif ins.op == Op.SUB:
                            uop.result = r[ins.rs1] - r[ins.rs2]
                        elif ins.op == Op.MUL:
                            uop.result = r[ins.rs1] * r[ins.rs2]
                        elif ins.op == Op.DIV:
                            denom = r[ins.rs2]
                            uop.result = 0 if denom == 0 else (r[ins.rs1] // denom)
                elif stage == StageType.MEM:
                    ins = uop.ins
                    if ins.op == Op.LOAD and uop.mem_value is None:
                        uop.mem_value = state.mem.get(ins.addr, 0)
                    elif ins.op == Op.STORE:
                        state.mem[ins.addr] = state.regs[ins.rs1]

            for sid in range(len(stages) - 1, -1, -1):
                uop = pipe.slots[sid]
                if uop is None:
                    continue
                stage = stages[sid]

                if stage == StageType.WB:
                    if uop.ins.op != Op.NOP and uop.pc >= 0:
                        self._commit_uop(uop, state, committed, pending_writes)
                        commit_cycles[uop.pc] = cycle
                        commits.append(CommitEvent(pipeline=pid, pc=uop.pc, ins=uop.ins))
                    pipe.slots[sid] = None
                    continue

                if sid + 1 < len(stages) and pipe.slots[sid + 1] is None:
                    if stage == StageType.EX and needs_ex(uop.ins) and uop.ex_remaining > 0:
                        continue
                    pipe.slots[sid + 1] = uop
                    pipe.slots[sid] = None

        return commits

    @staticmethod
    def _commit_uop(
        uop: MicroOp,
        state: CPUState,
        committed: Set[int],
        pending_writes: Set[int],
    ) -> None:
        ins = uop.ins
        if ins.op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV):
            state.regs[ins.rd] = int(uop.result if uop.result is not None else 0)
            pending_writes.discard(ins.rd)
        elif ins.op == Op.LOAD:
            state.regs[ins.rd] = int(uop.mem_value if uop.mem_value is not None else 0)
            pending_writes.discard(ins.rd)
        committed.add(uop.pc)

    def _snapshot_labels(self) -> List[List[Optional[str]]]:
        labels: List[List[Optional[str]]] = []
        for pipe in self.pipes:
            row: List[Optional[str]] = []
            for slot in pipe.slots:
                if slot is None:
                    row.append(None)
                elif slot.ins.op == Op.NOP:
                    row.append("NOP")
                else:
                    row.append(f"{slot.pc}:{slot.ins.op.name}")
            labels.append(row)
        return labels


def make_default_pipelines() -> List[PipelineDesc]:
    ex_all = EXUnit(
        supported_ops={Op.ADD, Op.SUB, Op.MUL, Op.DIV},
        latency_by_op={Op.ADD: 1, Op.SUB: 1, Op.MUL: 2, Op.DIV: 3},
    )
    ex_muldiv = EXUnit(
        supported_ops={Op.MUL, Op.DIV},
        latency_by_op={Op.MUL: 2, Op.DIV: 3},
    )
    return [
        PipelineDesc(stages=[StageType.EX, StageType.MEM, StageType.WB], ex_unit=ex_all),
        PipelineDesc(stages=[StageType.EX, StageType.WB], ex_unit=ex_muldiv),
        PipelineDesc(stages=[StageType.MEM, StageType.WB], ex_unit=None),
    ]


def make_single_pipeline() -> List[PipelineDesc]:
    ex = EXUnit(
        supported_ops={Op.ADD, Op.SUB, Op.MUL, Op.DIV},
        latency_by_op={Op.ADD: 1, Op.SUB: 1, Op.MUL: 2, Op.DIV: 3},
    )
    return [
        PipelineDesc(stages=[StageType.EX, StageType.MEM, StageType.WB], ex_unit=ex),
    ]


def parse_stage(token: str) -> StageType:
    t = token.strip().upper()
    if t == "EX":
        return StageType.EX
    if t == "MEM":
        return StageType.MEM
    if t == "WB":
        return StageType.WB
    raise ValueError(f"Unknown stage: {token}")


def parse_pipeline_config(path: Path) -> List[PipelineDesc]:
    import json

    raw = json.loads(path.read_text(encoding="utf-8"))
    pipelines = []
    for item in raw["pipelines"]:
        stages = [parse_stage(s) for s in item["stages"]]
        ex_unit = None
        if "supported_ops" in item:
            ops = {Op[name] for name in item["supported_ops"]}
            latency = {Op[name]: int(v) for name, v in item.get("latency", {}).items()}
            ex_unit = EXUnit(supported_ops=ops, latency_by_op=latency)
        pipelines.append(PipelineDesc(stages=stages, ex_unit=ex_unit))
    return pipelines


_RE_COMMENT = re.compile(r"[#;].*$")
_RE_ARITH = re.compile(r"^(ADD|SUB|MUL|DIV)\s+r(\d+)\s*,\s*r(\d+)\s*,\s*r(\d+)\s*$", re.IGNORECASE)
_RE_LOAD = re.compile(r"^LOAD\s+r(\d+)\s*,\s*\[(\d+)\]\s*$", re.IGNORECASE)
_RE_STORE = re.compile(r"^STORE\s*\[(\d+)\]\s*,\s*r(\d+)\s*$", re.IGNORECASE)
_RE_NOP = re.compile(r"^NOP\s*$", re.IGNORECASE)


def parse_instruction(text: str) -> Instruction:
    line = _RE_COMMENT.sub("", text).strip()
    if not line:
        raise ValueError("empty")

    if _RE_NOP.match(line):
        return Instruction(Op.NOP)

    m = _RE_ARITH.match(line)
    if m:
        op_name, rd, rs1, rs2 = m.groups()
        return Instruction(Op[op_name.upper()], rd=int(rd), rs1=int(rs1), rs2=int(rs2))

    m = _RE_LOAD.match(line)
    if m:
        rd, addr = m.groups()
        return Instruction(Op.LOAD, rd=int(rd), addr=int(addr))

    m = _RE_STORE.match(line)
    if m:
        addr, rs1 = m.groups()
        return Instruction(Op.STORE, rs1=int(rs1), addr=int(addr))

    raise ValueError(f"Cannot parse instruction: {text.strip()}")


def parse_program(path: Path) -> List[Instruction]:
    program: List[Instruction] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = _RE_COMMENT.sub("", raw_line).strip()
        if not stripped:
            continue
        try:
            program.append(parse_instruction(stripped))
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return program


def format_bundle(bundle: Sequence[Instruction]) -> str:
    return " | ".join(str(ins) for ins in bundle)


def write_bundles(path: Path, bundles: Sequence[Sequence[Instruction]]) -> None:
    lines = [format_bundle(bundle) for bundle in bundles]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_bundles(path: Path, width: int) -> List[List[Instruction]]:
    bundles: List[List[Instruction]] = []
    for line_no, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = _RE_COMMENT.sub("", raw_line).strip()
        if not stripped:
            continue
        parts = [part.strip() for part in stripped.split("|")]
        bundle: List[Instruction] = []
        for part in parts:
            if not part:
                continue
            bundle.append(parse_instruction(part))
        if len(bundle) > width:
            raise ValueError(f"{path}:{line_no}: bundle width {len(bundle)} exceeds {width}")
        while len(bundle) < width:
            bundle.append(Instruction(Op.NOP))
        bundles.append(bundle)
    return bundles


def diff_states(ref: CPUState, got: CPUState) -> Tuple[List[str], List[str]]:
    reg_diff: List[str] = []
    mem_diff: List[str] = []

    max_regs = max(len(ref.regs), len(got.regs))
    for i in range(max_regs):
        rv = ref.regs[i] if i < len(ref.regs) else 0
        gv = got.regs[i] if i < len(got.regs) else 0
        if rv != gv:
            reg_diff.append(f"r{i}: expected {rv}, got {gv}")

    keys = sorted(set(ref.mem.keys()) | set(got.mem.keys()))
    for addr in keys:
        rv = ref.mem.get(addr, 0)
        gv = got.mem.get(addr, 0)
        if rv != gv:
            mem_diff.append(f"mem[{addr}]: expected {rv}, got {gv}")

    return reg_diff, mem_diff


def build_scheduler_adapter(fn: Callable[[IssueContext], List[Optional[int]]]) -> SchedulerProtocol:
    class _Adapter:
        def decide(self, ctx: IssueContext) -> List[Optional[int]]:
            return fn(ctx)

    return _Adapter()
