"""Additional Module 2 tests for execution, binary images, and the CLI."""

import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path

from tensor16 import AssemblyError, VMError, assemble, bytes_to_words, run_words, words_to_bytes


ROOT = Path(__file__).resolve().parent
NEURON = ROOT / "examples" / "01_neuron.asm"


class ExecutionTests(unittest.TestCase):
    def test_backward_branch_loop(self):
        program = assemble(
            "LDI R0, 0\nLDI R1, 4\nLDI R2, 1\n"
            "loop: ADD R0, R1\nSUB R1, R2\nJZ R1, done\nJMP loop\n"
            "done: OUT R0\nHALT"
        )
        self.assertEqual(run_words(program), [10])

    def test_mac_uses_original_values_when_all_operands_alias(self):
        program = assemble("LDI R0, -2\nMAC R0, R0, R0\nOUT R0\nHALT")
        self.assertEqual(run_words(program), [2])

    def test_load_uses_address_before_updating_the_same_register(self):
        program = assemble("LDI R1, 20\nLDI R2, -9\nST [R1], R2\nLD R1, [R1]\nOUT R1\nHALT")
        self.assertEqual(run_words(program), [-9])

    def test_conditional_target_is_checked_only_when_taken(self):
        # These words set R0 to 1 or 0, then conditionally jump outside the image.
        self.assertEqual(run_words([0x0001, 0x8003, 0xF000]), [])
        with self.assertRaises(VMError) as error:
            run_words([0x0000, 0x8003, 0xF000])
        self.assertEqual(str(error.exception), "run pc 1: branch target 3 outside program")

    def test_step_limit_counts_halt(self):
        program = assemble("LDI R0, 3\nOUT R0\nHALT")
        self.assertEqual(run_words(program, step_limit=3), [3])
        with self.assertRaises(VMError) as error:
            run_words(program, step_limit=2)
        self.assertEqual(str(error.exception), "run pc 2: step limit 2 exceeded")

    def test_registers_reset_each_run(self):
        program = assemble("IN R1\nADD R0, R1\nOUT R0\nHALT")
        self.assertEqual(run_words(program, [7]), [7])
        self.assertEqual(run_words(program, [-2]), [-2])

    def test_vm_rejects_noninteger_input_words(self):
        program = assemble("IN R0\nHALT")
        for invalid in ("2", 2.5, True):
            with self.subTest(input_word=invalid):
                with self.assertRaises(VMError) as error:
                    run_words(program, [invalid])
                self.assertEqual(str(error.exception), "run pc 0: input value must be an integer")

    def test_trace_exposes_store_and_relu_without_changing_output(self):
        trace = StringIO()
        program = assemble("LDI R0, -3\nST [R1], R0\nRELU R0\nOUT R0\nHALT")
        self.assertEqual(run_words(program, trace=trace), [0])
        self.assertEqual(run_words(program), [0])
        self.assertEqual(trace.getvalue().splitlines(), [
            "pc=000 word=0x01FD LDI next=001 R0:0->-3",
            "pc=001 word=0x2200 ST next=002 mem[0]=-3",
            "pc=002 word=0xD000 RELU next=003 R0:-3->0",
            "pc=003 word=0xB000 OUT next=004 out=0",
            "pc=004 word=0xF000 HALT halt",
        ])

    def test_trace_contains_only_completed_instructions_on_fault(self):
        trace = StringIO()
        program = assemble("LDI R0, 7\nOUT R0\nIN R1\nHALT")
        with self.assertRaises(VMError) as error:
            run_words(program, trace=trace)
        self.assertEqual(str(error.exception), "run pc 2: input exhausted")
        self.assertEqual(trace.getvalue().splitlines(), [
            "pc=000 word=0x0007 LDI next=001 R0:0->7",
            "pc=001 word=0xB000 OUT next=002 out=7",
        ])


class AssemblyAndBinaryTests(unittest.TestCase):
    def test_signed_hex_and_whitespace_in_memory_operand(self):
        program = assemble("ldi r1, -0x100\nst [ r0 ], r1\nld r2, [r0]\nout r2\nhalt")
        self.assertEqual(program[:3], [0x0300, 0x2040, 0x1400])
        self.assertEqual(run_words(program), [-256])

    def test_labels_are_case_sensitive(self):
        with self.assertRaises(AssemblyError) as error:
            assemble("JMP end\nEnd: HALT")
        self.assertEqual(str(error.exception), "assemble line 1: undefined label 'end'")

    def test_label_at_end_is_an_invalid_branch_target(self):
        with self.assertRaises(AssemblyError) as error:
            assemble("JMP end\nHALT\nend:")
        self.assertEqual(str(error.exception), "assemble line 1: branch target 2 outside program")

    def test_binary_loader_accepts_maximum_size(self):
        words = bytes_to_words(bytes.fromhex("F000") * 512)
        self.assertEqual(len(words), 512)
        self.assertEqual(run_words(words, step_limit=1), [])

    def test_binary_loader_rejects_empty_and_oversized_images(self):
        for binary in (b"", b"\xf0\x00" * 513):
            with self.subTest(byte_count=len(binary)):
                with self.assertRaises(VMError) as error:
                    bytes_to_words(binary)
                self.assertEqual(str(error.exception), "load: image must contain 1..512 instructions")

    def test_all_module1_examples_execute_from_round_tripped_binary(self):
        cases = [
            ("01_neuron.asm", [3]),
            ("02_hidden_layer.asm", [3, 0]),
            ("03_classifier.asm", [1]),
        ]
        for filename, expected in cases:
            with self.subTest(example=filename):
                words = assemble((ROOT / "examples" / filename).read_text(encoding="utf-8"))
                restored = bytes_to_words(words_to_bytes(words))
                self.assertEqual(restored, words)
                self.assertEqual(run_words(restored, [2, 1]), expected)


class CommandLineTests(unittest.TestCase):
    def command(self, *args):
        return subprocess.run(
            [sys.executable, str(ROOT / "tensor16.py"), *map(str, args)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=False,
        )

    def test_source_and_binary_trace_match_and_keep_stdout_clean(self):
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "neuron.bin"
            result = self.command("assemble", NEURON, "-o", binary)
            self.assertEqual(result.returncode, 0, result.stderr)
            source = self.command("run", NEURON, "--input", 2, 1, "--trace")
            compiled = self.command("run-bin", binary, "--input", 2, 1, "--trace")
        self.assertEqual((source.returncode, source.stdout), (0, "3\n"))
        self.assertEqual((compiled.returncode, compiled.stdout), (0, "3\n"))
        self.assertEqual(source.stderr, compiled.stderr)
        self.assertIn("pc=003 word=0xC050 MAC next=004 R0:1->7\n", source.stderr)
        self.assertIn("pc=006 word=0xC050 MAC next=007 R0:7->3\n", source.stderr)

    def test_cli_rejects_malformed_decimal_input(self):
        result = self.command("run", NEURON, "--input", "nine")
        self.assertEqual((result.returncode, result.stdout), (2, ""))
        self.assertIn("invalid int value: 'nine'", result.stderr)

    def test_cli_rejects_oversized_binary(self):
        with tempfile.TemporaryDirectory() as temporary:
            binary = Path(temporary) / "long.bin"
            binary.write_bytes(b"\xf0\x00" * 513)
            result = self.command("run-bin", binary)
        self.assertEqual((result.returncode, result.stdout, result.stderr),
                         (1, "", "load: image must contain 1..512 instructions\n"))


if __name__ == "__main__":
    unittest.main()
