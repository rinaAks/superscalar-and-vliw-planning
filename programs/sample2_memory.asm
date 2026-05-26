# sample2_memory.asm
# Memory-heavy workload.

LOAD r1, [0]
LOAD r2, [1]
ADD r3, r1, r2
STORE [10], r3
LOAD r4, [10]
MUL r5, r4, r2
STORE [11], r5
LOAD r6, [11]
SUB r7, r6, r1
STORE [12], r7
