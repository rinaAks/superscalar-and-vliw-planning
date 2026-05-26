from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Sequence

from SuperScalarScheduler import SuperScalarScheduler
from VLIWCompiler import VLIWCompiler
from core import (
    CPUState,
    Conflict,
    CycleRecord,
    Instruction,
    IssueContext,
    Op,
    PipelineDesc,
    SimulationMetrics,
    SuperscalarSimulator,
    VLIWSimulator,
    default_state,
    diff_states,
    format_bundle,
    make_default_pipelines,
    make_single_pipeline,
    parse_bundles,
    parse_pipeline_config,
    parse_program,
    run_sequential,
    instr_reads,
    instr_writes,
    needs_ex,
    needs_mem,
    write_bundles,
)
from reference_impl import ReferenceSuperScalarScheduler, ReferenceVLIWCompiler


class InOrderSinglePipeScheduler:
    def decide(self, ctx: IssueContext) -> List[Optional[int]]:
        out: List[Optional[int]] = [None] * len(ctx.head_free)
        if not ctx.window:
            for i, free in enumerate(ctx.head_free):
                if free:
                    out[i] = -1
            return out
        if not ctx.head_free or not ctx.head_free[0]:
            return out

        entry = ctx.window[0]
        ins = entry.ins
        cap = ctx.pipeline_caps[0]

        if needs_ex(ins) and (not cap.has_ex or ins.op not in cap.ex_ops):
            return out
        if needs_mem(ins) and not cap.has_mem:
            return out
        if any(reg in ctx.pending_writes for reg in instr_reads(ins)):
            return out
        if any(reg in ctx.pending_writes for reg in instr_writes(ins)):
            return out
        if ins.op in (Op.LOAD, Op.STORE) and ctx.next_mem_pc is not None and entry.pc != ctx.next_mem_pc:
            return out

        out[0] = entry.pc
        return out


def _format_regs(regs: Sequence[int], limit: int = 16) -> str:
    clipped = regs[:limit]
    body = ", ".join(f"r{i}={v}" for i, v in enumerate(clipped))
    if len(regs) > limit:
        body += ", ..."
    return body


def _format_pipeline_row(pipeline_id: int, stages: Sequence[str], labels: Sequence[Optional[str]]) -> str:
    chunks = []
    for st, lab in zip(stages, labels):
        chunks.append(f"{st}={lab if lab is not None else '-'}")
    return f"P{pipeline_id}: " + " | ".join(chunks)


def _format_mem_delta(prev_mem: Optional[dict[int, int]], current_mem: dict[int, int], limit: int = 10) -> str:
    if prev_mem is None:
        return "(initial snapshot)"
    keys = sorted(set(prev_mem.keys()) | set(current_mem.keys()))
    delta = []
    for addr in keys:
        pv = prev_mem.get(addr, 0)
        cv = current_mem.get(addr, 0)
        if pv != cv:
            delta.append(f"[{addr}]: {pv} -> {cv}")
    if not delta:
        return "no changes"
    if len(delta) > limit:
        return ", ".join(delta[:limit]) + ", ..."
    return ", ".join(delta)


def print_cycle_record(
    record: CycleRecord,
    pipelines: Sequence[PipelineDesc],
    prev_record: Optional[CycleRecord] = None,
) -> None:
    print(f"Cycle {record.cycle}")
    for pid, pipe in enumerate(pipelines):
        stage_names = [stage.name for stage in pipe.stages]
        print("  " + _format_pipeline_row(pid, stage_names, record.stage_labels[pid]))

    print("  Issue decisions:")
    for event in record.issue_events:
        slot = "-" if event.choice is None else str(event.choice)
        print(f"    P{event.pipeline}: choice={slot}, {event.status}, {event.detail}")

    if record.commits:
        commit_text = ", ".join(f"P{c.pipeline}:pc{c.pc}:{c.ins.op.name}" for c in record.commits)
        print(f"  Commits: {commit_text}")
    else:
        print("  Commits: none")

    if record.conflicts:
        print("  Conflicts:")
        for conf in record.conflicts:
            pc = "-" if conf.pc is None else str(conf.pc)
            print(f"    P{conf.pipeline} pc={pc}: {conf.reason}")

    pending = ", ".join(f"r{r}" for r in sorted(record.pending_writes))
    print(f"  Pending writes: {pending if pending else '-'}")
    print("  Registers: " + _format_regs(record.regs))
    prev_mem = prev_record.mem if prev_record else None
    print("  Memory delta: " + _format_mem_delta(prev_mem, record.mem))


def interactive_replay(
    title: str,
    records: Sequence[CycleRecord],
    pipelines: Sequence[PipelineDesc],
) -> None:
    if not records:
        print(f"[{title}] No cycle records.")
        return

    idx = 0
    print(f"[{title}] Interactive replay mode.")
    print("Commands: n=next, p=prev, g <cycle>=goto cycle, q=quit")

    while True:
        print("\n" + "=" * 72)
        prev = records[idx - 1] if idx > 0 else None
        print_cycle_record(records[idx], pipelines, prev_record=prev)
        cmd = input("[interactive] > ").strip()

        if cmd in ("q", "quit", "exit"):
            break
        if cmd in ("n", "next", ""):
            if idx < len(records) - 1:
                idx += 1
            else:
                print("Already at last cycle.")
            continue
        if cmd in ("p", "prev"):
            if idx > 0:
                idx -= 1
            else:
                print("Already at cycle 0.")
            continue
        if cmd.startswith("g "):
            parts = cmd.split(maxsplit=1)
            try:
                target = int(parts[1])
            except ValueError:
                print("Usage: g <cycle_number>")
                continue
            if target < 0 or target >= len(records):
                print(f"Cycle out of range: [0..{len(records)-1}]")
                continue
            idx = target
            continue

        print("Unknown command. Use n, p, g <cycle>, q")


def print_metrics(metrics: SimulationMetrics) -> None:
    print(f"  cycles: {metrics.cycles}")
    print(f"  retired instructions: {metrics.retired_instructions}")
    print(f"  throughput (IPC): {metrics.throughput:.4f}")
    print(f"  avg latency (cycles): {metrics.avg_latency:.3f}")
    print(f"  max latency (cycles): {metrics.max_latency}")
    print(f"  stall cycles: {metrics.stall_cycles}")
    print(f"  conflicts: {metrics.conflicts}")


def print_conflicts(conflicts: Sequence[Conflict], limit: int = 15) -> None:
    if not conflicts:
        return
    print(f"Conflicts detected: {len(conflicts)}")
    for conf in list(conflicts)[:limit]:
        pc = "-" if conf.pc is None else str(conf.pc)
        print(f"  cycle={conf.cycle}, pipeline={conf.pipeline}, pc={pc}: {conf.reason}")
    if len(conflicts) > limit:
        print(f"  ... and {len(conflicts) - limit} more")


def _choose_scheduler(name: str):
    if name == "reference":
        return ReferenceSuperScalarScheduler()
    return SuperScalarScheduler()


def _choose_compiler(name: str):
    if name == "reference":
        return ReferenceVLIWCompiler()
    return VLIWCompiler()


def run_single_pipeline_reference(program: Sequence[Instruction], init: CPUState, max_cycles: int):
    single = make_single_pipeline()
    sim = SuperscalarSimulator(pipelines=single, window_size=1, max_cycles=max_cycles)
    out = sim.run(program=program, init=init, scheduler=InOrderSinglePipeScheduler())
    return out


def run_superscalar(
    program: Sequence[Instruction],
    pipelines: Sequence[PipelineDesc],
    init: CPUState,
    scheduler_name: str,
    window_size: int,
    max_cycles: int,
    interactive: bool,
) -> None:
    print("\n=== SuperScalar mode ===")
    scheduler = _choose_scheduler(scheduler_name)

    ref_seq = run_sequential(program, init)
    ref_single = run_single_pipeline_reference(program, init, max_cycles=max_cycles)

    sim = SuperscalarSimulator(pipelines=pipelines, window_size=window_size, max_cycles=max_cycles)
    result = sim.run(program=program, init=init, scheduler=scheduler)

    ok = result.final_state.regs == ref_seq.regs and result.final_state.mem == ref_seq.mem
    print(f"Scheduler: {scheduler_name}")
    print(f"Correctness vs single-pipeline reference: {ok}")

    reg_diff, mem_diff = diff_states(ref_seq, result.final_state)
    if not ok:
        if reg_diff:
            print("Register mismatches:")
            for line in reg_diff[:20]:
                print(f"  {line}")
            if len(reg_diff) > 20:
                print(f"  ... and {len(reg_diff)-20} more")
        if mem_diff:
            print("Memory mismatches:")
            for line in mem_diff[:20]:
                print(f"  {line}")
            if len(mem_diff) > 20:
                print(f"  ... and {len(mem_diff)-20} more")

    print("Metrics (superscalar):")
    print_metrics(result.metrics())

    print("Metrics (single-pipeline baseline model):")
    print_metrics(ref_single.metrics())

    if ref_single.metrics().cycles > 0:
        speedup = ref_single.metrics().cycles / max(1, result.metrics().cycles)
        print(f"Speedup vs single-pipeline baseline: {speedup:.3f}x")

    print_conflicts(result.conflicts)

    if interactive:
        interactive_replay("SuperScalar", result.records, pipelines)


def run_vliw(
    program: Sequence[Instruction],
    pipelines: Sequence[PipelineDesc],
    init: CPUState,
    compiler_name: str,
    bundles_in: Optional[Path],
    bundles_out: Optional[Path],
    show_bundles: bool,
    max_cycles: int,
    interactive: bool,
) -> None:
    print("\n=== VLIW mode ===")

    if bundles_in is not None:
        bundles = parse_bundles(bundles_in, width=len(pipelines))
        print(f"Loaded bundles from {bundles_in}")
    else:
        compiler = _choose_compiler(compiler_name)
        bundles = compiler.compile(program=program, pipelines=pipelines)
        print(f"Compiler: {compiler_name}")

    if bundles_out is not None:
        write_bundles(bundles_out, bundles)
        print(f"Saved bundles to {bundles_out}")

    if show_bundles:
        print("Bundles:")
        for cycle, bundle in enumerate(bundles):
            print(f"  [{cycle:03d}] {format_bundle(bundle)}")

    ref_seq = run_sequential(program, init)
    sim = VLIWSimulator(pipelines=pipelines, max_cycles=max_cycles)
    result = sim.run(bundles=bundles, init=init, expected_instruction_count=len(program))

    ok = result.final_state.regs == ref_seq.regs and result.final_state.mem == ref_seq.mem
    print(f"Correctness vs single-pipeline reference: {ok}")

    reg_diff, mem_diff = diff_states(ref_seq, result.final_state)
    if not ok:
        if reg_diff:
            print("Register mismatches:")
            for line in reg_diff[:20]:
                print(f"  {line}")
            if len(reg_diff) > 20:
                print(f"  ... and {len(reg_diff)-20} more")
        if mem_diff:
            print("Memory mismatches:")
            for line in mem_diff[:20]:
                print(f"  {line}")
            if len(mem_diff) > 20:
                print(f"  ... and {len(mem_diff)-20} more")

    print("Metrics (VLIW execution):")
    print_metrics(result.metrics())
    print_conflicts(result.conflicts)

    if interactive:
        interactive_replay("VLIW", result.records, pipelines)


def build_arg_parser() -> argparse.ArgumentParser:
    repo_root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Superscalar/VLIW teaching simulator")
    parser.add_argument("--mode", choices=["superscalar", "vliw", "both"], default="both")
    parser.add_argument(
        "--program",
        type=Path,
        default=repo_root / "programs" / "sample1_arith.asm",
        help="Path to assembly program",
    )
    parser.add_argument("--config", type=Path, default=None, help="JSON config for pipelines")
    parser.add_argument("--window", type=int, default=12, help="Scheduler window size for superscalar")
    parser.add_argument("--scheduler", choices=["student", "reference"], default="student")
    parser.add_argument("--compiler", choices=["student", "reference"], default="student")
    parser.add_argument("--bundles-in", type=Path, default=None, help="Read precompiled VLIW bundles")
    parser.add_argument("--bundles-out", type=Path, default=None, help="Write VLIW bundles to file")
    parser.add_argument("--show-bundles", action="store_true")
    parser.add_argument("--max-cycles", type=int, default=50000)
    parser.add_argument("--regs", type=int, default=8)
    parser.add_argument("--mem-size", type=int, default=64)
    parser.add_argument("--interactive", action="store_true", help="Step-by-step replay with next/prev")
    parser.add_argument("--list-programs", action="store_true", help="Print sample programs and exit")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent

    if args.list_programs:
        sample_dir = repo_root / "programs"
        for path in sorted(sample_dir.glob("*.asm")):
            print(path)
        return

    if args.config is not None:
        pipelines = parse_pipeline_config(args.config)
    else:
        pipelines = make_default_pipelines()

    program = parse_program(args.program)
    init = default_state(num_regs=args.regs, mem_size=args.mem_size)

    if args.mode in ("superscalar", "both"):
        run_superscalar(
            program=program,
            pipelines=pipelines,
            init=init,
            scheduler_name=args.scheduler,
            window_size=args.window,
            max_cycles=args.max_cycles,
            interactive=args.interactive,
        )

    if args.mode in ("vliw", "both"):
        run_vliw(
            program=program,
            pipelines=pipelines,
            init=init,
            compiler_name=args.compiler,
            bundles_in=args.bundles_in,
            bundles_out=args.bundles_out,
            show_bundles=args.show_bundles,
            max_cycles=args.max_cycles,
            interactive=args.interactive,
        )


if __name__ == "__main__":
    main()
