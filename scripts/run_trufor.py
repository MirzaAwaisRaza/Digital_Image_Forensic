
import argparse
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent.parent

TRUFOR_DIR = PROJECT_DIR / "TruFor" / "TruFor_train_test"
TEST_SCRIPT = TRUFOR_DIR / "test.py"

DEFAULT_OUTPUT = PROJECT_DIR / "TruFor_Results"


def run_trufor(input_path, output_dir):
    input_path = Path(input_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(f"Input image not found: {input_path}")

    if not TEST_SCRIPT.is_file():
        raise FileNotFoundError(f"TruFor test.py not found: {TEST_SCRIPT}")

    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / (input_path.name + ".npz")

    command = [
        sys.executable,
        str(TEST_SCRIPT),
        "-g", "-1",
        "-in", str(input_path),
        "-out", str(output_path),
        "-exp", "trufor_ph3",
        "TEST.MODEL_FILE",
        "pretrained_models/trufor.pth.tar"
    ]

    print("Starting TruFor inference...")
    subprocess.run(command, cwd=TRUFOR_DIR, check=True)

    if not output_path.is_file() or output_path.stat().st_size == 0:
        raise RuntimeError("TruFor did not generate a valid output file.")

    print("TruFor inference completed successfully.")
    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run TruFor on an image or folder.")

    parser.add_argument(
        "--input",
        required=True,
        help="Path to an image or folder of images"
    )

    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT),
        help="Folder where TruFor results will be saved"
    )

    args = parser.parse_args()

    run_trufor(args.input, args.output)
