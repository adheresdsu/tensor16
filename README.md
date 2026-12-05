# Tensor16

Final Project Module 1 · Custom ASM Language Design

Open **Tensor16_Module_1_Specification.pdf** for the language definition, all 16 instruction encodings, the example listings, and the required diagnostics.

## Run the examples

Unzip the project and open a terminal in the extracted folder. Use Python 3.8 or later. The reference assembler, simulator, and tests use the Python standard library.

```sh
python3 tensor16.py run examples/01_neuron.asm --input 2 1
python3 tensor16.py run examples/02_hidden_layer.asm --input 2 1
python3 tensor16.py run examples/03_classifier.asm --input 2 1
```

The first program prints `3`. The second prints `3` and `0` on separate lines. The third prints `1`. Run the classifier with `--input 0 2` to exercise the class-0 path. A tie goes to class 0, as in the signed-input fixture `--input -5 -4`.

## Assemble to machine code

```sh
python3 tensor16.py assemble examples/01_neuron.asm
python3 tensor16.py assemble examples/01_neuron.asm -o neuron.bin
python3 tensor16.py run-bin neuron.bin --input 2 1
```

The first command prints one hexadecimal word per line. The second writes a raw binary with two bytes per instruction, most significant byte first. The third runs that binary and prints `3`. The command-line runner prints output after a successful halt and reports execution errors to standard error.

## Run the automated tests

```sh
python3 -m unittest -v
```

The tests check the machine word for each opcode, the three example outputs, alternate predictions, the tie rule, signed and memory boundaries, overflow, shift behavior, and exact assembler and simulator diagnostics.

## Scope and acknowledgment

The examples use small integer inputs and weights chosen to make their results easy to trace. The two-class example is the Module 1 demonstration of the instruction set. An 8×8 digit recognizer would build on the same operations in a later module.

The project follows the Module 14 assignment prompt supplied in the conversation. OpenAI ChatGPT assisted with developing the Tensor16 design, drafting the specification, writing the examples and tests, and implementing the reference runner. The example weights and test cases were created for this project.
