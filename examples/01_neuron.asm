# Input values are x0 and x1, in that order.
# h = max(0, 1 + 3*x0 - 4*x1).
LDI R0, 1
IN R1
LDI R2, 3
MAC R0, R1, R2
IN R1
LDI R2, -4
MAC R0, R1, R2
RELU R0
OUT R0
HALT
