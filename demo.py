"""Run a self-checking, short Tensor16 proof of concept."""

from io import StringIO
from pathlib import Path

from tensor16 import AssemblyError, assemble, bytes_to_words, run_words, words_to_bytes


EXAMPLES = Path(__file__).resolve().parent / "examples"


def verify(label, actual, expected):
    if actual != expected:
        raise SystemExit(f"{label}: expected {expected!r}, got {actual!r}")
    print(f"{label} -> {actual!r} (expected {expected!r})")


def main():
    cases = (
        ("01_neuron.asm", [3]),
        ("02_hidden_layer.asm", [3, 0]),
        ("03_classifier.asm", [1]),
    )
    programs = {}
    trace = StringIO()
    print("Tensor16 Module 2 demonstration")
    print("\nModule 1 examples")
    for filename, expected in cases:
        source = (EXAMPLES / filename).read_text(encoding="utf-8")
        words = assemble(source)
        programs[filename] = words
        actual = run_words(words, [2, 1], trace=trace if filename == "01_neuron.asm" else None)
        verify(f"{filename} input [2, 1]", actual, expected)

    print("\nNeuron trace (multiply and accumulate)")
    for line in trace.getvalue().splitlines():
        if " MAC " in line:
            print(line)

    print("\nClassifier from an assembled binary image")
    image = words_to_bytes(programs["03_classifier.asm"])
    binary_words = bytes_to_words(image)
    print(f"Binary image: {len(binary_words)} instructions, {len(image)} bytes")
    verify("Binary classifier input [2, 1]", run_words(binary_words, [2, 1]), [1])
    verify("Binary classifier input [0, 2]", run_words(binary_words, [0, 2]), [0])

    print("\nInvalid source")
    try:
        assemble("MAC R8, R1, R2")
    except AssemblyError as error:
        verify("Rejected register", str(error), "assemble line 1: invalid register 'R8'")
    else:
        raise SystemExit("The assembler accepted an invalid register.")

    print("\nAll demonstration checks passed.")


if __name__ == "__main__":
    main()
