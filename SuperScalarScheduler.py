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


class SuperScalarScheduler:
    def decide(self, ctx: IssueContext) -> List[Optional[int]]:
        decisions: List[Optional[int]] = [None] * len(ctx.head_free)

        free_pipes = [
            pid for pid, free in enumerate(ctx.head_free)
            if free
        ]

        print(f"free_pipes: {free_pipes}")

        if not free_pipes:
            return decisions

        if not ctx.window:
            for pid in free_pipes:
                decisions[pid] = -1
            return decisions

        used_regs: Set[int] = set()
        memory_used = False

        for entry in ctx.window:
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

            # RAW / WAW against previous cycles
            if reads & ctx.pending_writes:
                continue

            if writes & ctx.pending_writes:
                continue

            # RAW/WAW внутри текущего цикла
           # зависимости с более старыми инструкциями в окне
            blocked = False

            for older in ctx.window:
                if older.pc >= pc:
                    break

                older_reads = instr_reads(older.ins)
                older_writes = instr_writes(older.ins)

                # older -> current RAW
                if older_writes & reads:
                    blocked = True

                # WAR
                if older_reads & writes:
                    blocked = True

                # WAW
                if older_writes & writes:
                    blocked = True

                if blocked:
                    break

            if blocked:
                continue


            # зависимости внутри текущего cycle
            if reads & used_regs:
                continue

            if writes & used_regs:
                continue
            if writes & used_regs:
                continue

            # найти подходящий pipeline
            selected_pid = None

            for pid in free_pipes:
                cap = ctx.pipeline_caps[pid]

                if supports(cap, ins):
                    selected_pid = pid
                    break

            if selected_pid is None:
                continue

            decisions[selected_pid] = pc

            free_pipes.remove(selected_pid)

            used_regs |= writes

            if ins.op in (Op.LOAD, Op.STORE):
                memory_used = True

        # свободные pipeline -> NOP
        for pid in free_pipes:
            decisions[pid] = -1

        print(f"decisions: {decisions}")
        return decisions