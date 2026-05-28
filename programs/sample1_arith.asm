# sample1_arith.asm
# Pure ALU workload with dependencies and independent ops.

# LOAD r1, [5]
# LOAD r0, [1]
ADD r1, r0, r0
ADD r2, r0, r0
MUL r3, r1, r2
ADD r4, r1, r2
SUB r5, r4, r1
DIV r6, r5, r2
ADD r7, r4, r5
MUL r1, r7, r2
SUB r2, r1, r4
ADD r3, r2, r7
