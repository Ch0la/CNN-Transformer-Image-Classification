import argparse
import csv
from pathlib import Path

import torch
from torch import nn

from src.data.dataset import get_dataloaders
from src.models.cnn import SimpleCNN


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


def parse_args():
    parser = argparse.ArgumentParser(description="Train the CIFAR-10 CNN.")
    parser.add_argument("--data-dir", default="data", help="Directory for CIFAR-10 data.")
    parser.add_argument("--epochs", type=int, default=10, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=64, help="Training batch size.")
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument(
        "--results-csv",
        default="output/checkpoints/training_results.csv",
        help="File for per-epoch training and validation metrics.",
    )
    parser.add_argument(
        "--checkpoint-path",
        default="output/checkpoints/cnn_checkpoint.pth",
        help="File for the trained model weights.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Training device; auto selects CUDA when available.",
    )
    return parser.parse_args()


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
    model = SimpleCNN().to(device)
    loss_function = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    results_path = Path(args.results_csv)
    checkpoint_path = Path(args.checkpoint_path)
    results_path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    with results_path.open("w", newline="", encoding="utf-8") as results_file:
        results_writer = csv.DictWriter(
            results_file,
            fieldnames=(
                "epoch",
                "train_loss",
                "train_accuracy",
                "val_loss",
                "val_accuracy",
            ),
        )
        results_writer.writeheader()

        for epoch in range(1, args.epochs + 1):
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
            print(
                f"Epoch {epoch}/{args.epochs} "
                f"- train loss: {train_loss:.4f}, accuracy: {train_accuracy:.2%} "
                f"- val loss: {val_loss:.4f}, accuracy: {val_accuracy:.2%}"
            )

    torch.save(model.state_dict(), checkpoint_path)
    print(f"Saved training results to {results_path}")
    print(f"Saved model weights to {checkpoint_path}")

    test_loss, test_accuracy = validate(
        model, test_loader, loss_function, device
    )
    print(f"Test loss: {test_loss:.4f}, accuracy: {test_accuracy:.2%}")


if __name__ == "__main__":
    main()
