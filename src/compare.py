from inference_base import generate_base
from inference_finetuned import generate_finetuned


def compare(prompt):
    print("\n==============================")
    print("PROMPT:")
    print(prompt)
    print("==============================\n")

    base = generate_base(prompt)
    fine = generate_finetuned(prompt)

    print(" BASE MODEL:\n")
    print(base)

    print("\n FINE-TUNED MODEL:\n")
    print(fine)


if __name__ == "__main__":
    prompt = """### Instruction:
Solve minimum subarray  problem
### Output:
"""

    compare(prompt)