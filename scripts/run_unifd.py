
import argparse
import sys
import time
from pathlib import Path

import torch
from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent.parent

UNIFD_DIR = PROJECT_DIR / "UniversalFakeDetect"
CHECKPOINT = UNIFD_DIR / "pretrained_weights" / "fc_weights.pth"


def load_unifd_model():

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"UniFD checkpoint not found: {CHECKPOINT}"
        )

    if str(UNIFD_DIR) not in sys.path:
        sys.path.insert(0, str(UNIFD_DIR))

    from models import get_model

    print("Loading UniFD model on CPU...")

    model = get_model("CLIP:ViT-L/14")

    state_dict = torch.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=True
    )

    model.fc.load_state_dict(state_dict)
    model.eval()

    print("UniFD model loaded successfully.")

    return model


def run_unifd(input_path, model):

    input_path = Path(input_path).resolve()

    if not input_path.is_file():
        raise FileNotFoundError(
            f"Input image not found: {input_path}"
        )

    print(f"Input image: {input_path}")

    with Image.open(input_path) as image:
        image = image.convert("RGB")
        tensor = model.preprocess(image).unsqueeze(0)

    start_time = time.perf_counter()

    with torch.no_grad():
        raw_output = model(tensor)
        fake_score = torch.sigmoid(raw_output).item()

    elapsed = time.perf_counter() - start_time

    if fake_score >= 0.5:
        prediction = "AI-generated / Fake"
    else:
        prediction = "Real-image class"

    results = {
        "prediction": prediction,
        "fake_score": fake_score,
        "raw_output": raw_output.item(),
        "inference_time": elapsed
    }

    print("\n--- UniFD Results ---")
    print(f"Prediction: {prediction}")
    print(f"Fake score: {fake_score:.8f}")
    print(f"Raw output: {raw_output.item():.8f}")
    print(f"CPU inference time: {elapsed:.2f} seconds")

    return results


if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Run UniFD on a single image using CPU."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to the input image"
    )

    args = parser.parse_args()

    model = load_unifd_model()

    run_unifd(args.input, model)
