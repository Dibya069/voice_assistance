
import argparse
from pathlib import Path
import jiwer


# Reference transcript is stored alongside this Python script.
REFERENCE_FILE = Path(__file__).parent / "test/num.txt"


def analyze_wer(transcription: str, reference_text: str):
    """
    Calculate Word Error Rate and display detailed alignment errors.

    Args:
        transcription: Generated ASR transcription.
        reference_text: Original ground-truth transcription.
    """

    transforms = jiwer.Compose([
        jiwer.ExpandCommonEnglishContractions(),
        jiwer.ToLowerCase(),
        jiwer.RemovePunctuation(),
        jiwer.RemoveMultipleSpaces(),
        jiwer.Strip(),
        jiwer.ReduceToListOfListOfWords(),
    ])

    output = jiwer.process_words(
        reference_text,
        transcription,
        reference_transform=transforms,
        hypothesis_transform=transforms,
    )

    print("\n========== WER EVALUATION ==========\n")

    print(f"WER           : {output.wer:.4f} ({output.wer * 100:.2f}%)")
    print(f"Substitutions : {output.substitutions}")
    print(f"Deletions     : {output.deletions}")
    print(f"Insertions    : {output.insertions}")
    print(f"Hits          : {output.hits}")

    print("\n========== ERROR DETAILS ==========\n")

    for chunk in output.alignments[0]:

        ref_words = output.references[0][
            chunk.ref_start_idx:chunk.ref_end_idx
        ]

        hyp_words = output.hypotheses[0][
            chunk.hyp_start_idx:chunk.hyp_end_idx
        ]

        if chunk.type != "equal":
            print(f"Type: {chunk.type.upper()}")
            print("REF :", " ".join(ref_words) or "<EMPTY>")
            print("HYP :", " ".join(hyp_words) or "<EMPTY>")
            print("-" * 50)

    print("\n====================================\n")


def main():
    parser = argparse.ArgumentParser(
        description="Evaluate ASR transcription using JiWER."
    )

    parser.add_argument(
        "generated_file",
        type=str,
        help="Path to the generated ASR transcription .txt file"
    )

    args = parser.parse_args()

    generated_path = Path(args.generated_file)

    if not REFERENCE_FILE.exists():
        raise FileNotFoundError(
            f"Reference file not found: {REFERENCE_FILE}"
        )

    if not generated_path.is_file():
        raise FileNotFoundError(
            f"Generated transcript not found: {generated_path}"
        )

    reference_text = REFERENCE_FILE.read_text(encoding="utf-8")
    transcription = generated_path.read_text(encoding="utf-8")

    if not reference_text.strip() or not transcription.strip():
        raise ValueError("Reference or generated transcript is empty.")

    print(f"Reference : {REFERENCE_FILE}")
    print(f"Generated : {generated_path}")

    analyze_wer(transcription, reference_text)


if __name__ == "__main__":
    main()
