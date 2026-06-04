from __future__ import annotations

from typing import List, Optional, Set

from core import IssueContext, Op, instr_reads, instr_writes, pipeline_can_accept


# class SuperScalarScheduler:
"""
    Student file.

    Baseline strategy:
    - looks only at the first visible instruction in the window,
    - tries to put it into pipeline 0 only,
    - other pipelines stay idle.
"""

"""
    ctx.head_free - число конвейеров
    ctx.window - инструкции для выдачи (окно видимости)
    ctx.head_free[] - свободен ли конкретный конвейер
    ctx.next_mem_pc - какая следующая memory-инструкция должна быть выполнена

"""

from typing import List, Optional, Set

from core import (
    IssueContext,
    Op,
    instr_reads,
    instr_writes,
    needs_ex,
    needs_mem,
)

# функция для проверки, может ли конвейер принять инструкцию
def supports(cap, ins) -> bool:
    if ins.op == Op.NOP:
        return True

    if needs_ex(ins):
        if not cap.has_ex:
            return False
        if ins.op not in cap.ex_ops:
            return False

    if needs_mem(ins):
        if not cap.has_mem:
            return False

    return True


def pipeline_score(cap, ins) -> int:

    if ins.op in (Op.MUL, Op.DIV):
        # специализированные EX лучше
        return len(cap.ex_ops)

    if ins.op in (Op.ADD, Op.SUB):
        # обычные ALU лучше слать в широкие pipeline
        return -len(cap.ex_ops)

    if ins.op in (Op.LOAD, Op.STORE):
        # mem-only конвейеры лучше для memory-инструкций,
        # а универсальные остальным отдаются
        if cap.has_mem and not cap.has_ex:
            return -1
        return 0 if cap.has_mem else 100

    return 0


class SuperScalarScheduler:
    def decide(self, ctx: IssueContext) -> List[Optional[int]]:
        decisions: List[Optional[int]] = [None] * len(ctx.head_free)

        # свободные конвейеры
        free_pipes = [
            pid for pid, free in enumerate(ctx.head_free)
            if free
        ]

        if not free_pipes: # если нет свободных конвейеров, то ничего не выдаем
            return decisions

        if not ctx.window: # если нет инструкций для выдачи, то ставим NOP на свободные конвейеры
            for pid in free_pipes:
                decisions[pid] = -1
            return decisions
        
        cycle_writes: Set[int] = set()
        cycle_reads: Set[int] = set()
        issued_pcs: Set[int] = set()

        memory_used = False

        for entry in ctx.window: # проходим по окну видимости, пытаясь выдать инструкции на свободные конвейеры
            if not free_pipes:
                break

            pc = entry.pc
            ins = entry.ins

            reads = instr_reads(ins)
            writes = instr_writes(ins)

            # memory ordering
            if ins.op in (Op.LOAD, Op.STORE):
                if ctx.next_mem_pc is not None and pc != ctx.next_mem_pc:
                    continue

                if memory_used:
                    continue

            # зависимости с предыдущих циклов
            if reads & ctx.pending_writes:
                continue

            if writes & ctx.pending_writes:
                continue

            # older RAW:
            # нельзя обходить более старую инструкцию, если она пишет нужный регистр
            blocked = False

            for older in ctx.window:
                if older.pc >= pc:
                    break

                # если older уже вышел в этом цикле,,
                # то зависимость обработается через cycle_writes
                if older.pc in issued_pcs:
                    continue

                older_reads = instr_reads(older.ins)
                older_writes = instr_writes(older.ins)

                # RAW
                if older_writes & reads:
                    blocked = True
                    break

                # WAR
                if older_reads & writes:
                    blocked = True
                    break

                # WAW
                if older_writes & writes:
                    blocked = True
                    break

            if blocked:
                continue

            # зависимости внутри текущего цикла
            # нельзя выдавать инструкцию, если она читает/пишет регистр, который уже пишут выданные в этом цикле инструкции

            # RAW
            if reads & cycle_writes:
                continue

            # WAR
            if writes & cycle_reads:
                continue

            # WAW
            if writes & cycle_writes:
                continue

            # поиск конвейера для выдачи инструкции
            candidates = []

            for pid in free_pipes:
                cap = ctx.pipeline_caps[pid]

                if supports(cap, ins):
                    candidates.append(pid)

            if not candidates:
                continue

            selected_pid = min(
                candidates,
                key=lambda pid: (
                    pipeline_score(ctx.pipeline_caps[pid], ins),
                    pid,
                ),
            )

            decisions[selected_pid] = pc

            free_pipes.remove(selected_pid)

            issued_pcs.add(pc)

            cycle_reads |= reads
            cycle_writes |= writes
            if ins.op in (Op.LOAD, Op.STORE):
                memory_used = True

        # свободным конвейерам ставится NOP
        for pid in free_pipes:
            decisions[pid] = -1

        # print(f"decisions: {decisions}")

        return decisions