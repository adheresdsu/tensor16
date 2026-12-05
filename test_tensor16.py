"""Initial Module 1 conformance tests with fixed expected words and results."""

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tensor16 import AssemblyError, VMError, assemble, run_words, words_to_bytes


ROOT = Path(__file__).resolve().parent
EXAMPLES = ROOT / "examples"


class EncodingTests(unittest.TestCase):
    def test_all_sixteen_opcodes(self):
        source = """
LDI R1, -1
LD R2, [R3]
ST [R3], R2
ADD R2, R3
SUB R2, R3
AND R2, R3
OR R2, R3
JMP 0
JZ R2, 0
JN R2, 0
IN R2
OUT R2
MAC R0, R1, R2
RELU R2
ASR R2, 8
HALT
"""
        self.assertEqual(
            assemble(source),
            [0x03FF, 0x14C0, 0x2680, 0x34C0, 0x44C0, 0x54C0, 0x64C0,
             0x7000, 0x8400, 0x9400, 0xA400, 0xB400, 0xC050, 0xD400,
             0xE480, 0xF000],
        )

    def test_labels_case_comments_and_binary_byte_order(self):
        source = "jz r1, End # forward\nagain: JMP again\nEnd: HALT\n"
        self.assertEqual(assemble(source), [0x8202, 0x7001, 0xF000])
        self.assertEqual(words_to_bytes(assemble(source)), bytes.fromhex("82027001F000"))

    def test_signed_immediate_boundaries(self):
        source = "LDI R0, -256\nOUT R0\nLDI R7, 255\nOUT R7\nHALT"
        self.assertEqual(assemble(source), [0x0100, 0xB000, 0x0EFF, 0xBE00, 0xF000])
        self.assertEqual(run_words(assemble(source)), [-256, 255])

    def test_last_valid_instruction_address(self):
        source = "JMP last\n" + ("HALT\n" * 510) + "last: HALT\n"
        words = assemble(source)
        self.assertEqual(len(words), 512)
        self.assertEqual(words[0], 0x71FF)
        self.assertEqual(run_words(words, step_limit=2), [])


class ExampleTests(unittest.TestCase):
    def test_neuron(self):
        words = assemble((EXAMPLES / "01_neuron.asm").read_text())
        self.assertEqual(run_words(words, [2, 1]), [3])
        self.assertEqual(run_words(words, [0, 1]), [0])

    def test_hidden_layer(self):
        words = assemble((EXAMPLES / "02_hidden_layer.asm").read_text())
        self.assertEqual(run_words(words, [2, 1]), [3, 0])
        self.assertEqual(run_words(words, [0, 2]), [0, 2])

    def test_classifier_takes_both_branches(self):
        words = assemble((EXAMPLES / "03_classifier.asm").read_text())
        self.assertEqual(run_words(words, [2, 1]), [1])
        self.assertEqual(run_words(words, [0, 2]), [0])

    def test_classifier_tie_picks_class_zero(self):
        # Inputs -5 and -4 give h0=2, h1=1 and scores [4, 4].
        words = assemble((EXAMPLES / "03_classifier.asm").read_text())
        self.assertEqual(run_words(words, [-5, -4]), [0])


class ExecutionTests(unittest.TestCase):
    def test_memory_boundaries_and_initial_state(self):
        words = assemble("IN R1\nLD R2, [R1]\nOUT R2\nIN R2\n"
                         "ST [R1], R2\nLD R0, [R1]\nOUT R0\nHALT")
        self.assertEqual(run_words(words, [0, 8]), [0, 8])
        self.assertEqual(run_words(words, [2047, -8]), [0, -8])
        self.assertEqual(run_words(words, [2047, 4]), [0, 4])

    def test_arithmetic_wrap_and_bit_operations(self):
        words = assemble("IN R0\nLDI R1, 1\nADD R0, R1\nOUT R0\n"
                         "SUB R0, R1\nOUT R0\nLDI R0, -8\n"
                         "OR R0, R1\nOUT R0\nAND R0, R1\nOUT R0\nHALT")
        self.assertEqual(run_words(words, [2147483647]), [-2147483648, 2147483647, -7, 1])
        self.assertEqual(
            run_words(assemble("IN R0\nIN R1\nMAC R0, R1, R1\nOUT R0\nHALT"),
                      [-1, 65536]),
            [-1],
        )

    def test_shift_sign_extension_and_identity(self):
        words = assemble("LDI R0, -3\nASR R0, 0\nOUT R0\n"
                         "ASR R0, 1\nOUT R0\nASR R0, 31\nOUT R0\nHALT")
        self.assertEqual(run_words(words), [-3, -2, -1])

    def test_relu_zero_and_maximum_value(self):
        words = assemble("IN R0\nRELU R0\nOUT R0\nHALT")
        self.assertEqual(run_words(words, [0]), [0])
        self.assertEqual(run_words(words, [2147483647]), [2147483647])


class ErrorTests(unittest.TestCase):
    def test_assembler_errors(self):
        cases = [
            ("MAC R8, R1, R2", "assemble line 1: invalid register 'R8'"),
            ("JMP missing", "assemble line 1: undefined label 'missing'"),
            ("end: HALT\nend: HALT", "assemble line 2: duplicate label 'end'"),
            ("LDI R0, 256", "assemble line 1: immediate 256 outside -256..255"),
            ("ASR R0, 32", "assemble line 1: shift count 32 outside 0..31"),
            ("JMP 2\nHALT", "assemble line 1: branch target 2 outside program"),
            ("ADD R0", "assemble line 1: ADD expects 2 operands"),
            ("LD R0, R1", "assemble line 1: expected memory operand '[register]'"),
            ("MUL R0, R1", "assemble line 1: unknown instruction 'MUL'"),
            ("# empty", "assemble: program is empty"),
            ("HALT\n" * 513, "assemble line 513: program exceeds 512 instructions"),
        ]
        for source, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaises(AssemblyError) as error:
                    assemble(source)
                self.assertEqual(str(error.exception), expected)

    def test_simulator_errors(self):
        cases = [
            (assemble("IN R1\nLD R0, [R1]\nHALT"), [2048], 100,
             "run pc 1: memory address 2048 outside 0..2047"),
            (assemble("IN R1\nST [R1], R0\nHALT"), [-1], 100,
             "run pc 1: memory address -1 outside 0..2047"),
            (assemble("IN R0\nHALT"), [], 100, "run pc 0: input exhausted"),
            (assemble("IN R0\nHALT"), [2147483648], 100,
             "run pc 0: input value 2147483648 outside -2147483648..2147483647"),
            (assemble("OUT R0"), [], 100, "run pc 1: program counter outside program"),
            (assemble("loop: JMP loop"), [], 3, "run pc 0: step limit 3 exceeded"),
            ([0xC051, 0xF000], [], 100, "run pc 0: reserved bits must be zero"),
            ([0x7002, 0xF000], [], 100, "run pc 0: branch target 2 outside program"),
        ]
        for words, input_values, step_limit, expected in cases:
            with self.subTest(expected=expected):
                with self.assertRaises(VMError) as error:
                    run_words(words, input_values, step_limit=step_limit)
                self.assertEqual(str(error.exception), expected)


class CommandLineTests(unittest.TestCase):
    def command(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "tensor16.py"), *map(str, args)],
            cwd=ROOT,
            text=True,
            capture_output=True,
            check=False,
        )

    def test_binary_round_trip(self):
        source = EXAMPLES / "01_neuron.asm"
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "neuron.bin"
            compiled = self.command("assemble", source, "-o", binary)
            self.assertEqual((compiled.returncode, compiled.stdout, compiled.stderr), (0, "", ""))
            self.assertEqual(binary.read_bytes()[-2:], bytes.fromhex("F000"))
            executed = self.command("run-bin", binary, "--input", 2, 1)
            self.assertEqual((executed.returncode, executed.stdout, executed.stderr), (0, "3\n", ""))

    def test_cli_routes_errors_to_stderr(self):
        result = self.command("run", EXAMPLES / "01_neuron.asm")
        self.assertEqual((result.returncode, result.stdout, result.stderr),
                         (1, "", "run pc 1: input exhausted\n"))

    def test_incomplete_binary_word(self):
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "odd.bin"
            binary.write_bytes(b"\xF0")
            result = self.command("run-bin", binary)
        self.assertEqual((result.returncode, result.stdout, result.stderr),
                         (1, "", "load: binary length must be even\n"))


if __name__ == "__main__":
    unittest.main()
