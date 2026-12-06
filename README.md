# Tensor16

Final Project Module 2 · Working Implementation

Tensor16 is a custom assembler and simulator for a 16-instruction language. The examples compute a neuron, a hidden layer, and a two-class prediction. The [Module 1 specification](Tensor16_Module_1_Specification.pdf) defines the instruction encodings and machine behavior. The [progress report](Tensor16_Module_2_Progress_Report.pdf) summarizes completed, blocked, and remaining work.

## Build and run

Open a terminal in this project folder. Use Python 3.8 or later. The implementation and tests use the standard library. Python runs the source directly. The compile check below is optional.

```sh
python3 -m py_compile tensor16.py demo.py
python3 tensor16.py run examples/01_neuron.asm --input 2 1
python3 tensor16.py run examples/02_hidden_layer.asm --input 2 1
python3 tensor16.py run examples/03_classifier.asm --input 2 1
```

| Module 1 program | Input | Expected stdout, one value per line |
| --- | --- | --- |
| `examples/01_neuron.asm` | `2 1` | `3` |
| `examples/02_hidden_layer.asm` | `2 1` | `3`, `0` |
| `examples/03_classifier.asm` | `2 1` | `1` |

## Assemble and execute binary code

```sh
python3 tensor16.py assemble examples/03_classifier.asm
python3 tensor16.py assemble examples/03_classifier.asm -o classifier.bin
python3 tensor16.py run-bin classifier.bin --input 0 2
```

The first command prints the hexadecimal instruction words. The second writes two big-endian bytes per word. The third reads the binary and prints class `0`.

With `run` or `run-bin`, `--trace` sends completed instructions to stderr and keeps ordinary program results on stdout. A trace line shows the program counter, binary word, next address, and register changes or I/O effects. `HALT` ends the trace. `--step-limit N` overrides the default maximum of 100,000 completed instructions.

## Short proof of concept

```sh
python3 demo.py
python3 tensor16.py run examples/01_neuron.asm --input 2 1 --trace
```

The demo checks all three Module 1 outputs, shows the multiply-and-accumulate steps `1 -> 7 -> 3`, and executes the classifier from its binary image with input `0 2` to show the other class. It also shows a rejected register operand. Page 2 of the progress report and the [verification transcript](results/proof.txt) record the commands, actual outputs and exit statuses.

## Automated tests

```sh
python3 -m unittest -v
```

The suite contains 17 Module 1 tests and 18 new Module 2 tests. The new cases cover a backward loop, operand aliasing, binary compatibility with all three Module 1 examples, the halt step limit, trace behavior, and invalid source, binary, and input values. See the [recorded results](results/tests.txt).

Regenerate the records from the project folder with these commands.

```sh
python3 demo.py > results/demo.txt
python3 -m unittest -v > results/tests.txt 2>&1
```

## Implementation decisions and deviations

- The two-pass assembler resolves labels before encoding. Source and binary runs share one VM.
- The implementation uses the Module 1 instruction table as written. A fresh run creates its own registers, memory and output. Register arithmetic keeps the low 32 bits and interprets them as signed.
- Tracing is an optional CLI feature. The binary loader checks capacity before decoding and gives capacity errors priority when an image is both oversized and incomplete. The existing diagnostics remain the same for the Module 1 cases.
- The custom simulator is the implementation target. Course approval for the custom target still needs to be confirmed.

## Sources and collaboration

The project follows the supplied Module 1 and Module 2 assignment prompts. OpenAI ChatGPT assisted with the Tensor16 design, source, tests, documentation, and verification. The example weights and test fixtures were created for this project.
