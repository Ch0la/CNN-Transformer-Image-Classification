import argparse
import csv
from pathlib import Path

import torch
from torch import nn

from src.data.dataset import get_dataloaders
from src.models.cnn import SimpleCNN
from src.models.cnn_transformer import CNNTransformer


def train_one_epoch(model, data_loader, loss_function, optimizer, device):
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for images, labels in data_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        predictions = model(images)
        loss = loss_function(predictions, labels)
        loss.backward()
        optimizer.step()

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        correct += (predictions.argmax(dim=1) == labels).sum().item()
        total += batch_size

    return total_loss / total, correct / total


def validate(model, data_loader, loss_function, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images)
            loss = loss_function(predictions, labels)

            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            correct += (predictions.argmax(dim=1) == labels).sum().item()
            total += batch_size

    return total_loss / total, correct / total


def _last_completed_epoch(results_path):
    if not results_path.is_file() or results_path.stat().st_size == 0:
        return None

    with results_path.open("r", newline="", encoding="utf-8") as results_file:
        results_reader = csv.DictReader(results_file)
        if not results_reader.fieldnames or "epoch" not in results_reader.fieldnames:
            return None

        completed_epochs = []
        for row in results_reader:
            try:
                completed_epochs.append(int(row["epoch"]))
            except (TypeError, ValueError):
                continue

    return max(completed_epochs) if completed_epochs else None


def _save_checkpoint(checkpoint_path, model, optimizer, completed_epoch, args):
    torch.save(
        {
            "format_version": 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "completed_epoch": completed_epoch,
            "training_config": {
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
            },
        },
        checkpoint_path,
    )


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train a CIFAR-10 CNN or CNN-Transformer."
    )
    parser.add_argument(
        "--model",
        choices=("cnn", "cnn-transformer"),
        default="cnn",
        help="Model architecture to train (default: cnn).",
    )
    parser.add_argument("--data-dir", default="data", help="Directory for CIFAR-10 data.")
    parser.add_argument(
        "--epochs",
        type=int,
        default=10,
        help="Number of epochs to run (additional epochs when resuming).",
    )
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from the checkpoint and append results to the existing CSV.",
    )
    parser.add_argument(
        "--results-csv",
        help=(
            "File for per-epoch training and validation metrics "
            "(defaults to a model-specific file)."
        ),
    )
    parser.add_argument(
        "--checkpoint-path",
        help="File for the trained model weights (defaults to a model-specific file).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training device; auto selects CUDA when available.",
    )
    args = parser.parse_args()

    model_output_defaults = {
        "cnn": (
            "output/checkpoints/training_results.csv",
            "output/checkpoints/cnn_checkpoint.pth",
        ),
        "cnn-transformer": (
            "output/checkpoints/cnn_transformer_training_results.csv",
            "output/checkpoints/cnn_transformer_checkpoint.pth",
        ),
    }
    default_results_csv, default_checkpoint_path = model_output_defaults[args.model]
    if args.results_csv is None:
        args.results_csv = default_results_csv
    if args.checkpoint_path is None:
        args.checkpoint_path = default_checkpoint_path
    return args


def main():
    args = parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.learning_rate <= 0:
        raise SystemExit("epochs, batch size, and learning rate must be positive.")

    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("CUDA was requested but is not available.")
    device = torch.device(
        "cuda" if args.device == "cuda" or (
            args.device == "auto" and torch.cuda.is_available()
        ) else "cpu"
    )
    print(f"Using device: {device}")

    train_loader, val_loader, test_loader = get_dataloaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
    )
    model_class = SimpleCNN if args.model == "cnn" else CNNTransformer
    model = model_class().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    results_path = Path(args.results_csv)
    checkpoint_path = Path(args.checkpoint_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    completed_epoch = 0
    if args.resume:
        if not checkpoint_path.is_file():
            raise SystemExit(f"Cannot resume: checkpoint not found at {checkpoint_path}.")

        checkpoint = torch.load(checkpoint_path, map_location=device)
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
            if "optimizer_state_dict" not in checkpoint or "completed_epoch" not in checkpoint:
                raise SystemExit(
                    "Cannot resume: checkpoint is missing optimizer state or completed epoch."
                )
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            completed_epoch = checkpoint["completed_epoch"]
            if not isinstance(completed_epoch, int) or completed_epoch < 0:
                raise SystemExit("Cannot resume: checkpoint has an invalid completed epoch.")
            print(f"Restored model and optimizer from epoch {completed_epoch}.")
        elif isinstance(checkpoint, dict) and all(
            isinstance(key, str) and isinstance(value, torch.Tensor)
            for key, value in checkpoint.items()
        ):
            model.load_state_dict(checkpoint)
            csv_epoch = _last_completed_epoch(results_path)
            if csv_epoch is None:
                print(
                    "Legacy checkpoint contains model weights only; starting a fresh "
                    "optimizer. No completed epoch could be read from the results CSV, "
                    "so resuming from epoch 1."
                )
            else:
                completed_epoch = csv_epoch
                print(
                    "Legacy checkpoint contains model weights only; starting a fresh "
                    f"optimizer and continuing after epoch {completed_epoch} from the results CSV."
                )
        else:
            raise SystemExit(f"Cannot resume: unsupported checkpoint format at {checkpoint_path}.")

    fieldnames = (
        "epoch",
        "train_loss",
        "train_accuracy",
        "val_loss",
        "val_accuracy",
    )
    if args.resume and results_path.exists() and results_path.stat().st_size > 0:
        with results_path.open("r", newline="", encoding="utf-8") as results_file:
            existing_fieldnames = next(csv.reader(results_file), None)
        if existing_fieldnames != list(fieldnames):
            raise SystemExit(
                f"Cannot resume: results CSV has an unexpected header at {results_path}."
            )

    open_mode = "a" if args.resume else "w"
    with results_path.open(open_mode, newline="", encoding="utf-8") as results_file:
        results_writer = csv.DictWriter(
            results_file,
            fieldnames=fieldnames,
        )
        if not args.resume or results_path.stat().st_size == 0:
            results_writer.writeheader()

        total_epochs = completed_epoch + args.epochs
        for run_epoch in range(1, args.epochs + 1):
            epoch = completed_epoch + run_epoch
            train_loss, train_accuracy = train_one_epoch(
                model, train_loader, loss_function, optimizer, device
            )
            val_loss, val_accuracy = validate(
                model, val_loader, loss_function, device
            )
            results_writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "val_loss": val_loss,
                    "val_accuracy": val_accuracy,
                }
            )
            results_file.flush()
            _save_checkpoint(checkpoint_path, model, optimizer, epoch, args)
            print(
                f"Epoch {epoch}/{total_epochs} "
                f"- train loss: {train_loss:.4f}, accuracy: {train_accuracy:.2%} "
                f"- val loss: {val_loss:.4f}, accuracy: {val_accuracy:.2%}"
            )

    print(f"Saved training results to {results_path}")
    print(f"Saved training checkpoint to {checkpoint_path}")

    test_loss, test_accuracy = validate(
        model, test_loader, loss_function, device
    )
    print(f"Test loss: {test_loss:.4f}, accuracy: {test_accuracy:.2%}")


if __name__ == "__main__":
    main()
