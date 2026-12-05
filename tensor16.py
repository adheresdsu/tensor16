"""Assemble and run Tensor16 programs."""

import argparse
import operator
import re
import sys
from pathlib import Path


PROGRAM_WORDS = 512
DATA_WORDS = 2048
DEFAULT_STEP_LIMIT = 100_000
MIN_WORD = -(1 << 31)
MAX_WORD = (1 << 31) - 1
REGISTER = re.compile(r"[Rr]([0-7])")
LABEL = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
INTEGER = re.compile(r"[+-]?(?:0[xX][0-9A-Fa-f]+|[0-9]+)")

# Each operand field is (least significant bit, width, source syntax).
REG_A = (9, 3, "register")
REG_B = (6, 3, "register")
REG_C = (3, 3, "register")
MEM_A = (9, 3, "memory")
MEM_B = (6, 3, "memory")
IMM = (0, 9, "immediate")
TARGET = (0, 9, "target")
SHIFT = (4, 5, "shift count")
INSTRUCTIONS = (
    ("LDI", (REG_A, IMM)),
    ("LD", (REG_A, MEM_B)),
    ("ST", (MEM_A, REG_B)),
    ("ADD", (REG_A, REG_B)),
    ("SUB", (REG_A, REG_B)),
    ("AND", (REG_A, REG_B)),
    ("OR", (REG_A, REG_B)),
    ("JMP", (TARGET,)),
    ("JZ", (REG_A, TARGET)),
    ("JN", (REG_A, TARGET)),
    ("IN", (REG_A,)),
    ("OUT", (REG_A,)),
    ("MAC", (REG_A, REG_B, REG_C)),
    ("RELU", (REG_A,)),
    ("ASR", (REG_A, SHIFT)),
    ("HALT", ()),
)
OPCODES = {name: index for index, (name, _) in enumerate(INSTRUCTIONS)}
ALU = {"ADD": operator.add, "SUB": operator.sub, "AND": operator.and_, "OR": operator.or_}


class AssemblyError(ValueError):
    """An error in an assembly source file."""


class VMError(ValueError):
    """An error in a program image or during execution."""


def mask(width):
    return (1 << width) - 1


def signed(value, width):
    value &= mask(width)
    sign = 1 << (width - 1)
    return (value ^ sign) - sign


def parse_integer(token):
    if not INTEGER.fullmatch(token):
        raise ValueError(f"invalid integer '{token}'")
    magnitude = token.lstrip("+-")
    return int(token, 16 if magnitude[:2].lower() == "0x" else 10)


def operand_value(token, kind, labels, size):
    if kind == "memory":
        if not (token.startswith("[") and token.endswith("]")):
            raise ValueError("expected memory operand '[register]'")
        token = token[1:-1].strip()
        kind = "register"
    if kind == "register":
        match = REGISTER.fullmatch(token)
        if not match:
            raise ValueError(f"invalid register '{token}'")
        return int(match[1])
    if kind == "target":
        if LABEL.fullmatch(token):
            if token not in labels:
                raise ValueError(f"undefined label '{token}'")
            value = labels[token]
        else:
            value = parse_integer(token)
        if not 0 <= value < size:
            raise ValueError(f"branch target {value} outside program")
        return value
    value = parse_integer(token)
    lower, upper = (-256, 255) if kind == "immediate" else (0, 31)
    if not lower <= value <= upper:
        raise ValueError(f"{kind} {value} outside {lower}..{upper}")
    return value


def assemble(source):
    """Assemble a source string into a list of unsigned 16-bit words."""
    labels = {}
    lines = []
    for number, raw_line in enumerate(source.splitlines(), 1):
        line = raw_line.split("#", 1)[0].strip()
        if ":" in line:
            name, line = (part.strip() for part in line.split(":", 1))
            if not LABEL.fullmatch(name):
                raise AssemblyError(f"assemble line {number}: invalid label '{name}'")
            if name in labels:
                raise AssemblyError(f"assemble line {number}: duplicate label '{name}'")
            labels[name] = len(lines)
        if line:
            if len(lines) == PROGRAM_WORDS:
                raise AssemblyError(f"assemble line {number}: program exceeds 512 instructions")
            lines.append((number, line))
    if not lines:
        raise AssemblyError("assemble: program is empty")

    words = []
    for number, line in lines:
        name, *rest = line.split(None, 1)
        name = name.upper()
        try:
            if name not in OPCODES:
                raise ValueError(f"unknown instruction '{name}'")
            opcode = OPCODES[name]
            fields = INSTRUCTIONS[opcode][1]
            operands = [piece.strip() for piece in rest[0].split(",")] if rest else []
            if len(operands) != len(fields) or "" in operands:
                raise ValueError(f"{name} expects {len(fields)} operands")
            word = opcode << 12
            for token, (offset, width, kind) in zip(operands, fields):
                value = operand_value(token, kind, labels, len(lines))
                word |= (value & mask(width)) << offset
            words.append(word)
        except ValueError as exc:
            raise AssemblyError(f"assemble line {number}: {exc}") from None
    return words


def words_to_bytes(words):
    return b"".join(word.to_bytes(2, "big") for word in words)


def validate_image_size(word_count):
    if not 1 <= word_count <= PROGRAM_WORDS:
        raise VMError("load: image must contain 1..512 instructions")


def bytes_to_words(data):
    # Count a partial word here so oversized input fails the capacity check.
    validate_image_size((len(data) + 1) // 2)
    if len(data) % 2:
        raise VMError("load: binary length must be even")
    return [int.from_bytes(data[i:i + 2], "big") for i in range(0, len(data), 2)]


def decode(word, pc):
    if type(word) is not int or not 0 <= word <= 0xFFFF:
        raise VMError(f"run pc {pc}: instruction is not an unsigned 16-bit word")
    name, fields = INSTRUCTIONS[word >> 12]
    used_bits = 0xF000
    operands = []
    for offset, width, kind in fields:
        used_bits |= mask(width) << offset
        value = (word >> offset) & mask(width)
        operands.append(signed(value, width) if kind == "immediate" else value)
    if word & ~used_bits:
        raise VMError(f"run pc {pc}: reserved bits must be zero")
    return name, operands


def write_trace(stream, pc, word, name, prior, registers, next_pc, effect):
    state = ["halt" if next_pc is None else f"next={next_pc:03d}"]
    state.extend(
        f"R{index}:{old}->{new}"
        for index, (old, new) in enumerate(zip(prior, registers))
        if old != new
    )
    if effect is not None:
        state.append(effect)
    print(f"pc={pc:03d} word=0x{word:04X} {name} {' '.join(state)}", file=stream)


def run_words(words, input_values=(), *, step_limit=DEFAULT_STEP_LIMIT, trace=None):
    """Run on a fresh machine and optionally write completed steps to trace."""
    validate_image_size(len(words))
    if type(step_limit) is not int or step_limit <= 0:
        raise VMError("run: step limit must be a positive integer")
    registers = [0] * 8
    memory = [0] * DATA_WORDS
    inputs = iter(input_values)
    output = []
    pc = 0

    for _ in range(step_limit):
        if not 0 <= pc < len(words):
            raise VMError(f"run pc {pc}: program counter outside program")
        word = words[pc]
        name, operands = decode(word, pc)
        next_pc = pc + 1
        prior = tuple(registers) if trace is not None else None
        effect = None
        if name == "HALT":
            if trace is not None:
                write_trace(trace, pc, word, name, prior, registers, None, None)
            return output
        if name == "LDI":
            dest, value = operands
            registers[dest] = value
        elif name in {"LD", "ST"}:
            first, second = operands
            address = registers[second if name == "LD" else first]
            if not 0 <= address < DATA_WORDS:
                raise VMError(f"run pc {pc}: memory address {address} outside 0..2047")
            if name == "LD":
                registers[first] = memory[address]
            else:
                memory[address] = registers[second]
                if trace is not None:
                    effect = f"mem[{address}]={memory[address]}"
        elif name in ALU:
            dest, source = operands
            registers[dest] = signed(ALU[name](registers[dest], registers[source]), 32)
        elif name in {"JMP", "JZ", "JN"}:
            if name == "JMP":
                take_branch = True
            else:
                register = registers[operands[0]]
                take_branch = register == 0 if name == "JZ" else register < 0
            if take_branch:
                next_pc = operands[-1]
                if next_pc >= len(words):
                    raise VMError(f"run pc {pc}: branch target {next_pc} outside program")
        elif name == "IN":
            try:
                value = next(inputs)
            except StopIteration:
                raise VMError(f"run pc {pc}: input exhausted") from None
            if type(value) is not int:
                raise VMError(f"run pc {pc}: input value must be an integer")
            if not MIN_WORD <= value <= MAX_WORD:
                raise VMError(f"run pc {pc}: input value {value} outside {MIN_WORD}..{MAX_WORD}")
            registers[operands[0]] = value
            if trace is not None:
                effect = f"in={value}"
        elif name == "OUT":
            output.append(registers[operands[0]])
            if trace is not None:
                effect = f"out={output[-1]}"
        elif name == "MAC":
            dest, left, right = operands
            registers[dest] = signed(registers[dest] + registers[left] * registers[right], 32)
        elif name == "RELU":
            dest = operands[0]
            registers[dest] = max(0, registers[dest])
        elif name == "ASR":
            dest, count = operands
            registers[dest] >>= count
        if trace is not None:
            write_trace(trace, pc, word, name, prior, registers, next_pc, effect)
        pc = next_pc
    raise VMError(f"run pc {pc}: step limit {step_limit} exceeded")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compile_command = commands.add_parser("assemble", help="assemble a source file")
    compile_command.add_argument("path", type=Path)
    compile_command.add_argument("-o", "--output", type=Path, help="write a binary program image")
    for name, help_text in (("run", "run assembly source"), ("run-bin", "run a binary image")):
        command = commands.add_parser(name, help=help_text)
        command.add_argument("path", type=Path)
        command.add_argument("--input", nargs="*", type=int, default=[], help="decimal input words")
        command.add_argument("--step-limit", type=int, default=DEFAULT_STEP_LIMIT)
        command.add_argument("--trace", action="store_true", help="show completed instructions on stderr")
    args = parser.parse_args()

    try:
        if args.command == "run-bin":
            with args.path.open("rb") as image:
                words = bytes_to_words(image.read(2 * PROGRAM_WORDS + 1))
        else:
            words = assemble(args.path.read_text(encoding="utf-8"))
        if args.command == "assemble":
            if args.output is None:
                for word in words:
                    print(f"0x{word:04X}")
            else:
                args.output.write_bytes(words_to_bytes(words))
        else:
            trace = sys.stderr if args.trace else None
            for value in run_words(words, args.input, step_limit=args.step_limit, trace=trace):
                print(value)
    except (AssemblyError, VMError, OSError, UnicodeError) as exc:
        print(exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
