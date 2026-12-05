# Input values are x0 and x1.
IN R1
IN R2

# h0 = max(0, 1 + 3*x0 - 4*x1). Save it in memory word 0.
LDI R0, 1
LDI R3, 3
MAC R0, R1, R3
LDI R3, -4
MAC R0, R2, R3
RELU R0
LDI R4, 0
ST [R4], R0

# h1 = max(0, -x0 + x1). Save it in memory word 1.
LDI R0, 0
LDI R3, -1
MAC R0, R1, R3
LDI R3, 1
MAC R0, R2, R3
RELU R0
ADD R4, R3
ST [R4], R0

# Read the layer outputs back from memory in index order.
SUB R4, R3
LD R5, [R4]
OUT R5
ADD R4, R3
LD R5, [R4]
OUT R5
HALT
