from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import tomllib
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Iterable
from urllib.parse import urlsplit

from PIL import Image, ImageOps, ImageStat, UnidentifiedImageError


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp"}


@dataclass
class LabelRules:
    allowed_labels: set[str]
    browser_processes: set[str]
    browser_fallback: str
    unknown_fallback: str
    process_exact: dict[str, str]
    process_contains: list[tuple[str, str]]
    path_contains: list[tuple[str, str]]
    domain_suffix: list[tuple[str, str]]

    @classmethod
    def load(cls, path: Path) -> "LabelRules":
        with path.open("rb") as fp:
            config = tomllib.load(fp)

        settings = config["settings"]
        allowed_labels = set(settings["allowed_labels"])

        process_exact: dict[str, str] = {}
        for label, values in config.get("process_exact", {}).items():
            cls._validate_label(label, allowed_labels)
            for value in values:
                key = value.strip().lower()
                if key in process_exact:
                    raise ValueError(f"Duplicate process rule: {key}")
                process_exact[key] = label

        process_contains = cls._flatten_contains(config.get("process_contains", {}), allowed_labels)
        path_contains = cls._flatten_contains(config.get("path_contains", {}), allowed_labels)
        domain_suffix = cls._flatten_contains(config.get("domain_suffix", {}), allowed_labels)
        domain_suffix.sort(key=lambda item: len(item[0]), reverse=True)

        browser_fallback = settings["browser_fallback"]
        unknown_fallback = settings["unknown_fallback"]
        cls._validate_label(browser_fallback, allowed_labels)
        cls._validate_label(unknown_fallback, allowed_labels)
        return cls(
            allowed_labels=allowed_labels,
            browser_processes={value.lower() for value in settings["browser_processes"]},
            browser_fallback=browser_fallback,
            unknown_fallback=unknown_fallback,
            process_exact=process_exact,
            process_contains=process_contains,
            path_contains=path_contains,
            domain_suffix=domain_suffix,
        )

    @staticmethod
    def _validate_label(label: str, allowed_labels: set[str]) -> None:
        if label not in allowed_labels:
            raise ValueError(f"Unknown label in rule config: {label}")

    @classmethod
    def _flatten_contains(
        cls,
        section: dict[str, list[str]],
        allowed_labels: set[str],
    ) -> list[tuple[str, str]]:
        flattened: list[tuple[str, str]] = []
        for label, values in section.items():
            cls._validate_label(label, allowed_labels)
            flattened.extend((value.strip().lower(), label) for value in values)
        return flattened

    def classify(self, row: dict[str, str]) -> tuple[str, str]:
        process = normalize_process(row)
        process_path = (row.get("process_path") or "").strip().lower().replace("\\", "/")
        domain = url_domain((row.get("url") or "").strip())

        if process in self.process_exact:
            label = self.process_exact[process]
            return label, f"process_exact:{process}"

        for needle, label in self.process_contains:
            if needle in process:
                return label, f"process_contains:{needle}"

        for needle, label in self.path_contains:
            if needle in process_path:
                return label, f"path_contains:{needle}"

        for suffix, label in self.domain_suffix:
            if domain == suffix or domain.endswith(f".{suffix}"):
                return label, f"domain_suffix:{suffix}"

        if process in self.browser_processes:
            return self.browser_fallback, f"browser_fallback:{process}"
        if not process:
            return self.unknown_fallback, "missing_process"
        return self.unknown_fallback, f"unmapped_process:{process}"


@dataclass
class PreparedSample:
    id: str
    split: str
    source: str
    source_image_path: str
    image_path: str
    label: str
    label_reason: str
    timestamp: str
    active_process: str
    process_path: str
    url: str
    url_domain: str
    duplicate_hash: str
    original_width: int
    original_height: int
    resized_width: int
    resized_height: int


PREPARED_FIELDS = [field.name for field in fields(PreparedSample)]


def read_metadata(data_dir: Path) -> list[dict[str, str]]:
    metadata_paths = sorted(data_dir.glob("*/metadata.csv"))
    if (data_dir / "metadata.csv").exists():
        metadata_paths.insert(0, data_dir / "metadata.csv")

    rows: list[dict[str, str]] = []
    for metadata_path in metadata_paths:
        with metadata_path.open("r", encoding="utf-8-sig", newline="") as fp:
            current_rows = list(csv.DictReader(fp))
        for row in current_rows:
            row["_source_dir"] = str(metadata_path.parent)
            row["_source_name"] = data_dir.name if metadata_path.parent == data_dir else f"{data_dir.name}_{metadata_path.parent.name}"
        rows.extend(current_rows)
    return rows


def url_domain(url: str) -> str:
    if not url:
        return ""
    try:
        return (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""


def normalize_process(row: dict[str, str]) -> str:
    return (row.get("active_process") or "").strip().lower()


def stable_window_key(row: dict[str, str]) -> tuple[str, str, str]:
    return (
        normalize_process(row),
        (row.get("window_title") or "").strip(),
        (row.get("url") or "").strip(),
    )


def image_dhash(image: Image.Image) -> int:
    gray = ImageOps.grayscale(image)
    small = gray.resize((17, 9), Image.Resampling.LANCZOS)
    pixels = list(small.getdata())
    value = 0
    for row in range(9):
        for col in range(16):
            left = pixels[row * 17 + col]
            right = pixels[row * 17 + col + 1]
            value = (value << 1) | int(left > right)
    return value


def hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def is_near_duplicate(hash_value: int, seen_hashes: Iterable[int], threshold: int) -> bool:
    return any(hamming_distance(hash_value, seen) <= threshold for seen in seen_hashes)


def is_mostly_black(image: Image.Image, mean_threshold: float, dark_ratio_threshold: float) -> bool:
    width, height = 64, 36
    gray = ImageOps.grayscale(image.resize((width, height), Image.Resampling.BILINEAR))
    mean = ImageStat.Stat(gray).mean[0]
    dark_ratio = sum(1 for pixel in gray.getdata() if pixel < 12) / (width * height)
    return mean <= mean_threshold or dark_ratio >= dark_ratio_threshold


def remove_stable_window_edges(rows: list[dict[str, str]], min_run_length: int) -> tuple[list[dict[str, str]], Counter[str]]:
    if min_run_length <= 0:
        return rows, Counter()

    kept: list[dict[str, str]] = []
    drops: Counter[str] = Counter()
    index = 0
    while index < len(rows):
        key = stable_window_key(rows[index])
        end = index + 1
        while end < len(rows) and stable_window_key(rows[end]) == key:
            end += 1

        run = rows[index:end]
        if len(run) >= min_run_length:
            kept.extend(run[1:-1])
            drops["stable_window_edge"] += 2
        else:
            kept.extend(run)
        index = end
    return kept, drops


def split_stratified_tail(
    rows: list[dict[str, str]],
    val_ratio: float,
    min_val_per_class: int,
    label_rules: LabelRules,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    if val_ratio <= 0:
        return rows, []

    by_label: defaultdict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        label, _ = label_rules.classify(row)
        by_label[label].append(row)

    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []
    for label_rows in by_label.values():
        label_rows.sort(key=lambda row: row.get("timestamp", ""))
        count = len(label_rows)
        if count <= 1:
            train_rows.extend(label_rows)
            continue
        val_count = max(min_val_per_class, round(count * val_ratio))
        val_count = min(val_count, count - 1)
        train_rows.extend(label_rows[:-val_count])
        val_rows.extend(label_rows[-val_count:])

    train_rows.sort(key=lambda row: row.get("timestamp", ""))
    val_rows.sort(key=lambda row: row.get("timestamp", ""))
    return train_rows, val_rows


def resize_to_rect(image: Image.Image, width: int, height: int) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    return image.resize((width, height), Image.Resampling.LANCZOS)


def write_manifest(path: Path, rows: list[PreparedSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=PREPARED_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def prepare_rows(
    rows: list[dict[str, str]],
    output_dir: Path,
    split: str,
    label_rules: LabelRules,
    image_width: int,
    image_height: int,
    duplicate_threshold: int,
    max_same_url: int,
    black_mean_threshold: float,
    black_dark_ratio_threshold: float,
    seen_hashes: list[int] | None = None,
) -> tuple[list[PreparedSample], Counter[str], Counter[str]]:
    split_image_dir = output_dir / "images" / split
    split_image_dir.mkdir(parents=True, exist_ok=True)

    prepared: list[PreparedSample] = []
    seen_hashes = seen_hashes if seen_hashes is not None else []
    url_counts: defaultdict[str, int] = defaultdict(int)
    drop_reasons: Counter[str] = Counter()

    for row in rows:
        sample_id = row.get("id") or Path(row.get("image_path", "")).stem
        rel_source = row.get("image_path") or ""
        source_dir = Path(row["_source_dir"])
        source_image = source_dir / rel_source
        if not source_image.exists():
            drop_reasons["missing_image"] += 1
            continue
        if source_image.suffix.lower() not in IMAGE_EXTENSIONS:
            drop_reasons["unsupported_image"] += 1
            continue

        try:
            with Image.open(source_image) as image:
                original_width, original_height = image.size
                if is_mostly_black(image, black_mean_threshold, black_dark_ratio_threshold):
                    drop_reasons["mostly_black"] += 1
                    continue
                hash_value = image_dhash(image)
                if duplicate_threshold >= 0 and is_near_duplicate(hash_value, seen_hashes, duplicate_threshold):
                    drop_reasons["near_duplicate_screen"] += 1
                    continue
                seen_hashes.append(hash_value)
                resized = resize_to_rect(image, image_width, image_height)
        except (UnidentifiedImageError, OSError):
            drop_reasons["broken_image"] += 1
            continue

        url = (row.get("url") or "").strip()
        process = normalize_process(row)
        if max_same_url > 0 and process in label_rules.browser_processes and url:
            url_counts[url] += 1
            if url_counts[url] > max_same_url:
                drop_reasons["same_url_cap"] += 1
                continue

        label, reason = label_rules.classify(row)
        out_name = f"{row['_source_name']}_{sample_id}.jpg"
        out_rel = Path("images") / split / out_name
        out_path = output_dir / out_rel
        resized.save(out_path, format="JPEG", quality=92, optimize=True)

        prepared.append(
            PreparedSample(
                id=sample_id,
                split=split,
                source=row["_source_name"],
                source_image_path=str(rel_source),
                image_path=str(out_rel).replace(os.sep, "/"),
                label=label,
                label_reason=reason,
                timestamp=row.get("timestamp") or "",
                active_process=row.get("active_process") or "",
                process_path=row.get("process_path") or "",
                url=url,
                url_domain=url_domain(url),
                duplicate_hash=f"{hash_value:016x}",
                original_width=original_width,
                original_height=original_height,
                resized_width=image_width,
                resized_height=image_height,
            )
        )

    return prepared, Counter(row.label for row in prepared), drop_reasons


def write_summary(output_dir: Path, summary: dict[str, object]) -> None:
    with (output_dir / "summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, ensure_ascii=False, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare labeled resized dataset from raw collector folders.")
    parser.add_argument("--sources", nargs="+", default=["data"])
    parser.add_argument("--label-rules", default="configs/label_rules.toml")
    parser.add_argument("--val-sources", nargs="*", default=[])
    parser.add_argument("--val-strategy", choices=["none", "source", "stratified-tail"], default="none")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--min-val-per-class", type=int, default=1)
    parser.add_argument("--out", default="prepared_dataset")
    parser.add_argument("--image-width", type=int, default=384)
    parser.add_argument("--image-height", type=int, default=216)
    parser.add_argument("--duplicate-threshold", type=int, default=2, help="dHash Hamming distance threshold. -1 disables.")
    parser.add_argument("--max-same-url", type=int, default=0, help="Maximum kept samples per exact browser URL per split. 0 disables.")
    parser.add_argument("--stable-window-min-run", type=int, default=3, help="Remove first/last sample from contiguous same-window runs of at least this length. 0 disables.")
    parser.add_argument("--black-mean-threshold", type=float, default=8.0)
    parser.add_argument("--black-dark-ratio-threshold", type=float, default=0.98)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    label_rules = LabelRules.load(Path(args.label_rules).resolve())
    source_dirs = [Path(source).resolve() for source in args.sources]
    val_source_names = {Path(source).name for source in args.val_sources}
    output_dir = Path(args.out).resolve()

    if output_dir.exists():
        if not args.overwrite:
            raise SystemExit(f"Output folder already exists: {output_dir}. Use --overwrite to replace it.")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_raw: list[dict[str, str]] = []
    val_raw: list[dict[str, str]] = []
    edge_drops = {"train": Counter(), "val": Counter()}
    for source_dir in source_dirs:
        rows = read_metadata(source_dir)
        filtered_rows, drops = remove_stable_window_edges(rows, args.stable_window_min_run)
        split = "val" if args.val_strategy == "source" and source_dir.name in val_source_names else "train"
        edge_drops[split].update(drops)
        if split == "val":
            val_raw.extend(filtered_rows)
        else:
            train_raw.extend(filtered_rows)

    if args.val_strategy == "none":
        train_raw.extend(val_raw)
        val_raw = []
    elif args.val_strategy == "stratified-tail":
        combined_raw = sorted(train_raw + val_raw, key=lambda row: row.get("timestamp", ""))
        train_raw, val_raw = split_stratified_tail(
            combined_raw,
            args.val_ratio,
            args.min_val_per_class,
            label_rules,
        )

    shared_hashes: list[int] = []
    train_rows, train_labels, train_drops = prepare_rows(
        train_raw,
        output_dir,
        "train",
        label_rules,
        args.image_width,
        args.image_height,
        args.duplicate_threshold,
        args.max_same_url,
        args.black_mean_threshold,
        args.black_dark_ratio_threshold,
        shared_hashes,
    )
    val_rows, val_labels, val_drops = prepare_rows(
        val_raw,
        output_dir,
        "val",
        label_rules,
        args.image_width,
        args.image_height,
        args.duplicate_threshold,
        args.max_same_url,
        args.black_mean_threshold,
        args.black_dark_ratio_threshold,
        shared_hashes,
    )
    train_drops.update(edge_drops["train"])
    val_drops.update(edge_drops["val"])

    all_rows = train_rows + val_rows
    write_manifest(output_dir / "manifest.csv", all_rows)
    write_manifest(output_dir / "train.csv", train_rows)
    write_manifest(output_dir / "val.csv", val_rows)

    summary = {
        "sources": [str(source_dir) for source_dir in source_dirs],
        "label_rules": str(Path(args.label_rules).resolve()),
        "val_sources": sorted(val_source_names),
        "val_strategy": args.val_strategy,
        "val_ratio": args.val_ratio,
        "min_val_per_class": args.min_val_per_class,
        "output_dir": str(output_dir),
        "image_width": args.image_width,
        "image_height": args.image_height,
        "stable_window_min_run": args.stable_window_min_run,
        "duplicate_threshold": args.duplicate_threshold,
        "max_same_url": args.max_same_url,
        "black_mean_threshold": args.black_mean_threshold,
        "black_dark_ratio_threshold": args.black_dark_ratio_threshold,
        "kept": {"train": len(train_rows), "val": len(val_rows), "total": len(all_rows)},
        "labels": {"train": dict(train_labels), "val": dict(val_labels), "total": dict(Counter(row.label for row in all_rows))},
        "dropped": {"train": dict(train_drops), "val": dict(val_drops)},
    }
    write_summary(output_dir, summary)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
