import argparse
from pathlib import Path

import torch

from src.data.dataset import get_dataloaders
from src.models.cnn import SimpleCNN
from src.models.cnn_transformer import CNNTransformer

MODELI = {
    "cnn": (SimpleCNN, "output/checkpoints/cnn_checkpoint.pth"),
    "cnn-transformer": (CNNTransformer, "output/checkpoints/cnn_transformer_checkpoint.pth")
}

def parse_args():
    parser = argparse.ArgumentParser(description="Predict one CIFAR-10 validation image.")
    parser.add_argument("--model", choices = tuple(MODELI), default = "cnn")
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Zero-based index in the validation subset.",
    )
    parser.add_argument("--data-dir", default="data", help="Directory for CIFAR-10 data.")
    parser.add_argument(
        "--checkpoint-path",
        default=None,
        help="File containing the trained model weights.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Prediction device; auto selects CUDA when available.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_class, zadana_putanja = MODELI[args.model]
    checkpoint_path = Path(args.checkpoint_path or zadana_putanja)
    if not checkpoint_path.is_file():
        raise SystemExit(f"Checkpoint not found at {checkpoint_path}.")
    if args.index < 0:
        raise SystemExit("Validation sample index must be 0 or greater.")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")

    device = torch.device(
        "cuda"
        if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        )
        else "cpu"
    )
    _, val_loader, _ = get_dataloaders(data_dir=args.data_dir, batch_size=1)
    if args.index >= len(val_loader.dataset):
        raise SystemExit(
            f"Validation sample index {args.index} is out of range; "
            f"the validation subset contains {len(val_loader.dataset)} samples."
        )

    model = model_class().to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    if not isinstance(state_dict, dict):
        raise SystemExit(f"Unsupported checkpoint format at {checkpoint_path}.")
    model.load_state_dict(state_dict)
    model.eval()

    image, label = val_loader.dataset[args.index]
    with torch.no_grad():
        logits = model(image.unsqueeze(0).to(device))
        probabilities = torch.softmax(logits, dim=1)
        predicted_index = int(probabilities.argmax(dim=1).item())
        confidence = float(probabilities[0, predicted_index].item())

    class_names = val_loader.dataset.dataset.classes
    print(f"True class: {class_names[label]}")
    print(
        f"Predicted class: {class_names[predicted_index]} "
        f"(confidence: {confidence:.2%})"
    )


if __name__ == "__main__":
    main()
