# Input values are x0 and x1.
IN R1
IN R2

# Compute the two hidden activations and store them in words 0 and 1.
LDI R0, 1
LDI R3, 3
MAC R0, R1, R3
LDI R3, -4
MAC R0, R2, R3
RELU R0
LDI R4, 0
ST [R4], R0

LDI R0, 0
LDI R3, -1
MAC R0, R1, R3
LDI R3, 1
MAC R0, R2, R3
RELU R0
ADD R4, R3
ST [R4], R0

# Reload h0 and h1.
LD R2, [R4]
SUB R4, R3
LD R1, [R4]

# score0 = h0 + 2*h1. score1 = 1 + 2*h0 - h1.
LDI R0, 0
ADD R0, R1
LDI R3, 2
MAC R0, R2, R3

LDI R5, 1
MAC R5, R1, R3
SUB R5, R2

# Emit class 1 exactly when score1 > score0. Ties go to class 0.
# Check signs first so the subtraction is safe even at int32 extremes.
JN R5, score1_negative
JN R0, class_one
JMP compare_same_sign

score1_negative:
JN R0, compare_same_sign
JMP class_zero

compare_same_sign:
SUB R5, R0
JZ R5, class_zero
JN R5, class_zero

class_one:
LDI R6, 1
OUT R6
HALT

class_zero:
LDI R6, 0
OUT R6
HALT
