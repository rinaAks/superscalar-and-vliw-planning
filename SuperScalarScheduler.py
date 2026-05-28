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

"""
    def decide(self, ctx: IssueContext) -> List[Optional[int]]:
        num_pipelines = len(ctx.head_free)
        decisions: List[Optional[int]] = [None] * num_pipelines
        used_in_cycle: Set[int] = set()

        # Для каждого свободного конвейера
        for pid in range(num_pipelines):
            if not ctx.head_free[pid]:
                continue

            # Ищем первую подходящую инструкцию в окне
            for inst in ctx.window:
                if inst.pc in used_in_cycle:
                    continue

                if not self._can_issue(inst, pid, ctx):
                    continue

                # Можно выдать
                decisions[pid] = inst.pc
                used_in_cycle.add(inst.pc)
                break
            else:
                # Ничего не нашли - ставим NOP
                decisions[pid] = -1

        return decisions

    def _can_issue(self, inst, pid: int, ctx: IssueContext) -> bool:
        # 1. Проверка памяти для LOAD/STORE
        if inst.ins.op in (Op.LOAD, Op.STORE):
            if ctx.next_mem_pc is not None and inst.pc != ctx.next_mem_pc:
                return False

        # 2. Проверка RAW: читаемые регистры не должны быть в pending_writes
        reads = instr_reads(inst.ins)
        if reads & ctx.pending_writes:
            return False

        # 3. Проверка WAW: записываемые регистры не должны быть в pending_writes
        writes = instr_writes(inst.ins)
        if writes & ctx.pending_writes:
            return False

        # 4. Проверка: подходит ли конвейер
        if inst.ins.op != Op.NOP:
            caps = ctx.pipeline_caps[pid]
            if inst.ins.op in (Op.ADD, Op.SUB, Op.MUL, Op.DIV):
                if not caps.has_ex or inst.ins.op not in caps.ex_ops:
                    return False
            if inst.ins.op in (Op.LOAD, Op.STORE):
                if not caps.has_mem:
                    return False

        # 5. Проверка: не обгоняем ли старые инструкции
        for older in ctx.window:    
            if older.pc >= inst.pc:  # только более старые (меньше pc)
                continue
            
            older_reads = instr_reads(older.ins)
            older_writes = instr_writes(older.ins)
            reads = instr_reads(inst.ins)
            writes = instr_writes(inst.ins)
            
            # RAW: старая пишет, новая читает
            if older_writes & reads:
                return False
            # WAR: старая читает, новая пишет
            if older_reads & writes:
                return False
            # WAW: обе пишут
            if older_writes & writes:
                return False

        return True
    """

"""
    # изначальный decide: speedup 1.0, conflicts 12
    def decide(self, ctx: IssueContext) -> List[Optional[int]]:
        decisions: List[Optional[int]] = [None] * len(ctx.head_free)

        if not ctx.window:
            # добавлена проверка, свободен ли конвейер. параметры не поменялись
            for pid, free in enumerate(ctx.head_free):
                if free:
                    decisions[pid] = -1
            return decisions

        pc0 = ctx.window[0].pc
        ins0 = ctx.window[0].ins

        # memory ordering - проверка для избежания конфликтов
        if ins0.op in (Op.LOAD, Op.STORE):
            if ctx.next_mem_pc is not None and pc0 != ctx.next_mem_pc:
                return decisions

        if ctx.head_free and ctx.head_free[0]:
            decisions[0] = pc0

        return decisions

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

        print(f"decisions: {decisions}")

        return decisions