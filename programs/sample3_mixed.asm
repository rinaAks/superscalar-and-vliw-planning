# sample3_mixed.asm
# Mixed ALU + MEM with partial parallelism.

LOAD r1, [2]
LOAD r2, [3]
ADD r3, r1, r2
MUL r4, r1, r2
STORE [20], r3
SUB r5, r4, r1
DIV r6, r5, r2
LOAD r7, [20]
ADD r1, r7, r6
STORE [21], r1
MUL r2, r6, r3
STORE [22], r2
