from __future__ import annotations

import argparse
import csv
import json
import random
import shutil
import tomllib
from collections import Counter
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms


class ScreenshotDataset(Dataset):
    def __init__(self, csv_path: Path, root: Path, label_to_idx: dict[str, int], transform: transforms.Compose) -> None:
        self.root = root
        self.label_to_idx = label_to_idx
        self.transform = transform
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
            self.rows = list(csv.DictReader(fp))

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        row = self.rows[index]
        image_path = self.root / row["image_path"]
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            tensor = self.transform(image)
        return tensor, self.label_to_idx[row["label"]]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def read_labels(csv_path: Path) -> list[str]:
    if not csv_path.exists() or csv_path.stat().st_size == 0:
        return []
    with csv_path.open("r", encoding="utf-8-sig", newline="") as fp:
        return [row["label"] for row in csv.DictReader(fp)]


def build_transforms(image_width: int, image_height: int) -> tuple[transforms.Compose, transforms.Compose]:
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]
    train_transform = transforms.Compose(
        [
            transforms.Resize((image_height, image_width)),
            transforms.ColorJitter(brightness=0.08, contrast=0.08),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    eval_transform = transforms.Compose(
        [
            transforms.Resize((image_height, image_width)),
            transforms.ToTensor(),
            transforms.Normalize(mean=mean, std=std),
        ]
    )
    return train_transform, eval_transform


def build_model(num_classes: int, freeze_backbone: bool, pretrained: bool) -> nn.Module:
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def set_last_blocks_trainable(model: nn.Module, unfreeze_last_blocks: int) -> None:
    for param in model.features.parameters():
        param.requires_grad = False
    if unfreeze_last_blocks <= 0:
        return
    blocks = list(model.features.children())
    for block in blocks[-unfreeze_last_blocks:]:
        for param in block.parameters():
            param.requires_grad = True


def build_optimizer(
    model: nn.Module,
    classifier_lr: float,
    backbone_lr: float,
    weight_decay: float,
) -> torch.optim.Optimizer:
    classifier_params = [param for param in model.classifier.parameters() if param.requires_grad]
    backbone_params = [param for param in model.features.parameters() if param.requires_grad]
    groups = [{"params": classifier_params, "lr": classifier_lr}]
    if backbone_params:
        groups.append({"params": backbone_params, "lr": backbone_lr})
    return torch.optim.AdamW(groups, weight_decay=weight_decay)


def class_weights(labels: list[str], label_to_idx: dict[str, int], device: torch.device) -> torch.Tensor:
    counts = Counter(labels)
    total = sum(counts.values())
    weights = []
    for label, _ in sorted(label_to_idx.items(), key=lambda item: item[1]):
        weights.append(total / max(1, len(label_to_idx) * counts[label]))
    return torch.tensor(weights, dtype=torch.float32, device=device)


def weighted_sampler(labels: list[str], label_to_idx: dict[str, int]) -> WeightedRandomSampler:
    counts = Counter(labels)
    sample_weights = [1.0 / counts[label] for label in labels]
    return WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    scaler: torch.amp.GradScaler | None = None,
    mixed_precision: bool = True,
) -> tuple[float, list[int], list[int], list[list[float]]]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_count = 0
    y_true: list[int] = []
    y_pred: list[int] = []
    probabilities: list[list[float]] = []

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast(
                device_type=device.type,
                enabled=(device.type == "cuda" and mixed_precision),
            ):
                logits = model(images)
                loss = criterion(logits, labels)

            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None and device.type == "cuda":
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(dim=1)
            batch_size = labels.size(0)
            total_loss += loss.item() * batch_size
            total_count += batch_size
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())
            probabilities.extend(probs.detach().cpu().tolist())

    return total_loss / max(1, total_count), y_true, y_pred, probabilities


def save_predictions(
    path: Path,
    source_csv: Path,
    idx_to_label: dict[int, str],
    y_pred: list[int],
    probabilities: list[list[float]],
) -> None:
    with source_csv.open("r", encoding="utf-8-sig", newline="") as fp:
        rows = list(csv.DictReader(fp))
    fieldnames = list(rows[0].keys()) + ["pred_label", "pred_confidence"]
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        for row, pred, probs in zip(rows, y_pred, probabilities):
            out = dict(row)
            out["pred_label"] = idx_to_label[pred]
            out["pred_confidence"] = f"{max(probs):.6f}"
            writer.writerow(out)


def load_config(path: Path) -> dict[str, object]:
    with path.open("rb") as fp:
        config = tomllib.load(fp)

    experiment = config.get("experiment", {})
    data = config.get("data", {})
    model = config.get("model", {})
    training = config.get("training", {})
    fine_tuning = config.get("fine_tuning", {})
    runtime = config.get("runtime", {})
    return {
        "out_dir": experiment.get("output_dir", "runs"),
        "data_dir": data.get("directory", "prepared_dataset"),
        "image_width": data.get("image_width", 384),
        "image_height": data.get("image_height", 216),
        "architecture": model.get("architecture", "efficientnet_b0"),
        "pretrained": model.get("pretrained", True),
        "epochs": training.get("epochs", 30),
        "batch_size": training.get("batch_size", 16),
        "lr": training.get("classifier_learning_rate", 3e-4),
        "backbone_lr": training.get("backbone_learning_rate", 3e-5),
        "weight_decay": training.get("weight_decay", 1e-4),
        "class_weighted_loss": training.get("class_weighted_loss", True),
        "balanced_sampler": training.get("balanced_sampler", True),
        "freeze_backbone": fine_tuning.get("freeze_backbone_initially", True),
        "unfreeze_last_blocks": fine_tuning.get("unfreeze_last_blocks", 2),
        "unfreeze_at_epoch": fine_tuning.get("unfreeze_at_epoch", 6),
        "num_workers": runtime.get("num_workers", 0),
        "seed": runtime.get("seed", 42),
        "mixed_precision": runtime.get("mixed_precision", True),
    }


def parse_args() -> argparse.Namespace:
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", default="configs/train.toml")
    known, _ = bootstrap.parse_known_args()
    config_path = Path(known.config)
    defaults = load_config(config_path)

    parser = argparse.ArgumentParser(
        description="Fine-tune a pretrained CNN on prepared screenshots.",
        parents=[bootstrap],
    )
    parser.add_argument("--data-dir", default=defaults["data_dir"])
    parser.add_argument("--out-dir", default=defaults["out_dir"])
    parser.add_argument("--architecture", default=defaults["architecture"])
    parser.add_argument("--pretrained", action=argparse.BooleanOptionalAction, default=defaults["pretrained"])
    parser.add_argument("--epochs", type=int, default=defaults["epochs"])
    parser.add_argument("--batch-size", type=int, default=defaults["batch_size"])
    parser.add_argument("--lr", type=float, default=defaults["lr"])
    parser.add_argument("--backbone-lr", type=float, default=defaults["backbone_lr"])
    parser.add_argument("--weight-decay", type=float, default=defaults["weight_decay"])
    parser.add_argument(
        "--class-weighted-loss",
        action=argparse.BooleanOptionalAction,
        default=defaults["class_weighted_loss"],
    )
    parser.add_argument(
        "--balanced-sampler",
        action=argparse.BooleanOptionalAction,
        default=defaults["balanced_sampler"],
    )
    parser.add_argument("--image-width", type=int, default=defaults["image_width"])
    parser.add_argument("--image-height", type=int, default=defaults["image_height"])
    freeze_group = parser.add_mutually_exclusive_group()
    freeze_group.add_argument("--freeze-backbone", dest="freeze_backbone", action="store_true")
    freeze_group.add_argument("--unfreeze-backbone", dest="freeze_backbone", action="store_false")
    parser.set_defaults(freeze_backbone=defaults["freeze_backbone"])
    parser.add_argument("--unfreeze-last-blocks", type=int, default=defaults["unfreeze_last_blocks"])
    parser.add_argument("--unfreeze-at-epoch", type=int, default=defaults["unfreeze_at_epoch"])
    parser.add_argument("--num-workers", type=int, default=defaults["num_workers"])
    parser.add_argument("--seed", type=int, default=defaults["seed"])
    parser.add_argument("--mixed-precision", action=argparse.BooleanOptionalAction, default=defaults["mixed_precision"])
    args = parser.parse_args()
    args.config = str(config_path)
    return args


def main() -> int:
    args = parse_args()
    if args.architecture != "efficientnet_b0":
        raise SystemExit(f"Unsupported architecture: {args.architecture}")
    seed_everything(args.seed)

    data_dir = Path(args.data_dir).resolve()
    train_csv = data_dir / "train.csv"
    val_csv = data_dir / "val.csv"
    run_name = datetime.now().strftime("exp_%Y%m%d_%H%M%S")
    run_dir = Path(args.out_dir).resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.config, run_dir / "train_config.toml")

    train_labels = read_labels(train_csv)
    val_labels = read_labels(val_csv)
    labels = sorted(set(train_labels) | set(val_labels))
    if not labels:
        raise SystemExit("No training labels found. Run prepare_dataset.py first.")
    label_to_idx = {label: idx for idx, label in enumerate(labels)}
    idx_to_label = {idx: label for label, idx in label_to_idx.items()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_transform, eval_transform = build_transforms(args.image_width, args.image_height)
    train_dataset = ScreenshotDataset(train_csv, data_dir, label_to_idx, train_transform)
    val_dataset = ScreenshotDataset(val_csv, data_dir, label_to_idx, eval_transform) if val_labels else None

    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        sampler=weighted_sampler(train_labels, label_to_idx) if args.balanced_sampler else None,
        shuffle=not args.balanced_sampler,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
    )
    val_loader = (
        DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=device.type == "cuda",
        )
        if val_dataset is not None
        else None
    )

    model = build_model(len(labels), args.freeze_backbone, args.pretrained).to(device)
    loss_weights = class_weights(train_labels, label_to_idx, device) if args.class_weighted_loss else None
    criterion = nn.CrossEntropyLoss(weight=loss_weights)
    optimizer = build_optimizer(model, args.lr, args.backbone_lr, args.weight_decay)
    scaler = torch.amp.GradScaler(device="cuda", enabled=device.type == "cuda" and args.mixed_precision)
    unfreeze_applied = not args.freeze_backbone or args.unfreeze_last_blocks <= 0

    config = vars(args) | {
        "run_dir": str(run_dir),
        "device": str(device),
        "labels": labels,
        "train_count": len(train_dataset),
        "val_count": len(val_dataset) if val_dataset is not None else 0,
        "train_label_counts": dict(Counter(train_labels)),
        "val_label_counts": dict(Counter(val_labels)),
        "train_only": val_dataset is None,
    }
    (run_dir / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    (run_dir / "label_map.json").write_text(json.dumps(label_to_idx, ensure_ascii=False, indent=2), encoding="utf-8")

    best_macro_f1 = -1.0
    history: list[dict[str, float | int]] = []
    best_payload: dict[str, object] | None = None

    print(f"run_dir={run_dir}")
    print(f"device={device}")
    print(f"labels={labels}")

    for epoch in range(1, args.epochs + 1):
        if not unfreeze_applied and epoch >= args.unfreeze_at_epoch:
            set_last_blocks_trainable(model, args.unfreeze_last_blocks)
            optimizer = build_optimizer(model, args.lr, args.backbone_lr, args.weight_decay)
            unfreeze_applied = True
            print(
                f"unfroze last {args.unfreeze_last_blocks} EfficientNet feature block(s) "
                f"at epoch {epoch}; classifier_lr={args.lr:g}, backbone_lr={args.backbone_lr:g}"
            )

        train_loss, train_true, train_pred, _ = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            scaler,
            args.mixed_precision,
        )
        train_macro = f1_score(train_true, train_pred, average="macro", zero_division=0)
        row: dict[str, float | int | str] = {"epoch": epoch, "train_loss": train_loss, "train_macro_f1": train_macro}

        if val_loader is not None:
            val_loss, val_true, val_pred, val_probs = run_epoch(
                model,
                val_loader,
                criterion,
                None,
                device,
                mixed_precision=args.mixed_precision,
            )
            val_macro = f1_score(val_true, val_pred, average="macro", zero_division=0)
            val_weighted = f1_score(val_true, val_pred, average="weighted", zero_division=0)
            row.update({"val_loss": val_loss, "val_macro_f1": val_macro, "val_weighted_f1": val_weighted})
            checkpoint_score = val_macro
            checkpoint_score_name = "val_macro_f1"
        else:
            val_loss = 0.0
            val_true = []
            val_pred = []
            val_probs = []
            checkpoint_score = train_macro
            checkpoint_score_name = "train_macro_f1"
            row.update({"val_loss": "", "val_macro_f1": "", "val_weighted_f1": ""})

        history.append(row)
        if val_loader is not None:
            print(
                f"epoch {epoch:02d}/{args.epochs} "
                f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
                f"train_macro_f1={train_macro:.4f} val_macro_f1={val_macro:.4f} "
                f"val_weighted_f1={val_weighted:.4f}"
            )
        else:
            print(f"epoch {epoch:02d}/{args.epochs} train_loss={train_loss:.4f} train_macro_f1={train_macro:.4f}")

        if checkpoint_score > best_macro_f1:
            best_macro_f1 = checkpoint_score
            best_payload = {
                "model_state": model.state_dict(),
                "label_to_idx": label_to_idx,
                "config": config,
                "epoch": epoch,
                checkpoint_score_name: checkpoint_score,
            }
            torch.save(best_payload, run_dir / "best_model.pt")
            if val_loader is not None:
                save_predictions(run_dir / "predictions_val.csv", val_csv, idx_to_label, val_pred, val_probs)
                report = classification_report(
                    val_true,
                    val_pred,
                    labels=list(range(len(labels))),
                    target_names=labels,
                    zero_division=0,
                    output_dict=True,
                )
                matrix = confusion_matrix(val_true, val_pred, labels=list(range(len(labels))))
                (run_dir / "classification_report.json").write_text(
                    json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                (run_dir / "confusion_matrix.json").write_text(
                    json.dumps({"labels": labels, "matrix": matrix.tolist()}, ensure_ascii=False, indent=2), encoding="utf-8"
                )

    with (run_dir / "history.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    if best_payload is None:
        raise RuntimeError("No model checkpoint was saved.")

    print(f"best_{checkpoint_score_name}={best_macro_f1:.4f}")
    print(f"saved={run_dir / 'best_model.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
