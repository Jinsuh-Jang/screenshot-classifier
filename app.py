from __future__ import annotations

import argparse
import csv
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import mss
import torch
import tkinter as tk
from PIL import Image
from tkinter import ttk
from torch import nn
from torchvision import models, transforms


DISPLAY_LABELS = {
    "coding_docs": "코딩/문서",
    "communication": "커뮤니케이션",
    "game": "게임",
    "idle_unknown": "기타/판단 불가",
    "media": "미디어 시청",
    "system_file": "시스템/파일",
    "web_browsing": "웹서핑",
}


@dataclass
class PredictionRecord:
    timestamp: str
    capture_index: int
    image_path: str
    current_top3: list[tuple[str, float]]
    average_top3: list[tuple[str, float]]
    probabilities: list[float]
    averaged_probabilities: list[float]


class ScreenshotClassifier:
    def __init__(self, checkpoint_path: Path, device_name: str = "cpu") -> None:
        self.checkpoint_path = checkpoint_path
        if device_name == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but CUDA is not available in this PyTorch installation.")
        if device_name == "auto":
            device_name = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device_name)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.label_to_idx: dict[str, int] = checkpoint["label_to_idx"]
        self.idx_to_label = {idx: label for label, idx in self.label_to_idx.items()}
        config = checkpoint.get("config", {})
        image_width = int(config.get("image_width", config.get("image_size", 224)))
        image_height = int(config.get("image_height", config.get("image_size", 224)))
        self.model = self._build_model(len(self.label_to_idx))
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_height, image_width)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    @staticmethod
    def _build_model(num_classes: int) -> nn.Module:
        model = models.efficientnet_b0(weights=None)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    def capture_screen(self) -> Image.Image:
        with mss.mss() as sct:
            monitor = sct.monitors[0]
            shot = sct.grab(monitor)
            return Image.frombytes("RGB", shot.size, shot.rgb)

    def predict_image(self, image: Image.Image) -> list[float]:
        tensor = self.transform(image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probs = torch.softmax(logits, dim=1)
        return probs.squeeze(0).cpu().tolist()

    def capture_and_predict(self) -> tuple[Image.Image, list[float]]:
        image = self.capture_screen()
        probabilities = self.predict_image(image)
        return image, probabilities


def display_name(label: str) -> str:
    return DISPLAY_LABELS.get(label, label)


def top_predictions(probabilities: list[float], idx_to_label: dict[int, str], limit: int = 3) -> list[tuple[str, float]]:
    ranked = sorted(enumerate(probabilities), key=lambda item: item[1], reverse=True)
    return [(idx_to_label[idx], prob) for idx, prob in ranked[:limit]]


def format_ranked_lines(top_items: list[tuple[str, float]], show_probability: bool) -> str:
    lines = []
    for rank, (label, probability) in enumerate(top_items, start=1):
        name = display_name(label)
        if show_probability:
            lines.append(f"{rank:>2}. {name:<12} {probability:>7.2%}")
        else:
            lines.append(f"{rank:>2}. {name:<12}")
    return "\n".join(lines)


def format_main_prediction(top_items: list[tuple[str, float]], show_probability: bool, second_threshold: float) -> str:
    if not top_items:
        return "-"
    primary_label, primary_probability = top_items[0]
    text = display_name(primary_label)
    if show_probability:
        text += f" {primary_probability:.2%}"
    if len(top_items) > 1:
        second_label, second_probability = top_items[1]
        if second_probability >= second_threshold:
            if show_probability:
                text += f" (+{display_name(second_label)} {second_probability:.2%})"
            else:
                text += f" (+{display_name(second_label)})"
    return text


class ClassifierApp:
    def __init__(
        self,
        root: tk.Tk,
        classifier: ScreenshotClassifier,
        interval_seconds: int,
        initial_delay_seconds: int,
        smoothing_window: int,
        second_threshold: float,
    ) -> None:
        self.root = root
        self.classifier = classifier
        self.interval_seconds = interval_seconds
        self.initial_delay_seconds = initial_delay_seconds
        self.smoothing_window = smoothing_window
        self.second_threshold = second_threshold
        self.prob_history: deque[list[float]] = deque(maxlen=smoothing_window)
        self.event_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.run_id = ""
        self.capture_index = 0
        self.records: list[PredictionRecord] = []
        self.log_path: Path | None = None

        self.status_var = tk.StringVar(value="대기 중")
        self.current_var = tk.StringVar(value="-")
        self.average_var = tk.StringVar(value="-")
        self.count_var = tk.StringVar(value="0")
        self.model_var = tk.StringVar(value=str(classifier.checkpoint_path))
        self.device_var = tk.StringVar(value=f"추론 장치: {classifier.device.type.upper()}")
        self.show_probability_var = tk.BooleanVar(value=True)
        self.save_images_var = tk.BooleanVar(value=False)

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self.process_events)

    def _build_ui(self) -> None:
        self.root.title("Screenshot Activity Classifier")
        self.root.geometry("700x520")
        self.root.minsize(640, 480)

        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(outer, text="스크린샷 작업 분류기", font=("Segoe UI", 18, "bold")).pack(anchor=tk.W)
        ttk.Label(outer, textvariable=self.model_var, foreground="#555555", wraplength=640).pack(anchor=tk.W, pady=(4, 16))
        ttk.Label(outer, textvariable=self.device_var, foreground="#555555").pack(anchor=tk.W, pady=(0, 12))

        info = ttk.Frame(outer)
        info.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(info, text="상태", width=12).grid(row=0, column=0, sticky=tk.W)
        ttk.Label(info, textvariable=self.status_var, font=("Segoe UI", 11, "bold")).grid(row=0, column=1, sticky=tk.W)
        ttk.Label(info, text="추론 횟수", width=12).grid(row=1, column=0, sticky=tk.W, pady=(6, 0))
        ttk.Label(info, textvariable=self.count_var).grid(row=1, column=1, sticky=tk.W, pady=(6, 0))

        options = ttk.Frame(outer)
        options.pack(fill=tk.X, pady=(0, 12))
        ttk.Checkbutton(options, text="확률 표기", variable=self.show_probability_var, command=self.refresh_display).pack(
            side=tk.LEFT
        )
        ttk.Checkbutton(options, text="캡처 화면 저장", variable=self.save_images_var).pack(side=tk.LEFT, padx=(18, 0))

        prediction_frame = ttk.Frame(outer)
        prediction_frame.pack(fill=tk.BOTH, expand=True)

        current_frame = ttk.LabelFrame(prediction_frame, text="개별 캡처 예측", padding=12)
        current_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))
        ttk.Label(current_frame, textvariable=self.current_var, font=("Segoe UI", 15, "bold"), justify=tk.LEFT).pack(
            anchor=tk.W
        )

        average_frame = ttk.LabelFrame(prediction_frame, text=f"최근 {self.smoothing_window}회 softmax 평균", padding=12)
        average_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(8, 0))
        ttk.Label(average_frame, textvariable=self.average_var, font=("Segoe UI", 15, "bold"), justify=tk.LEFT).pack(
            anchor=tk.W
        )

        controls = ttk.Frame(outer)
        controls.pack(fill=tk.X, pady=(16, 0))
        self.start_button = ttk.Button(controls, text="시작", command=self.start)
        self.start_button.pack(side=tk.LEFT)
        self.stop_button = ttk.Button(controls, text="종료", command=self.stop, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(8, 0))
        ttk.Button(controls, text="로그 조회", command=self.open_log_window).pack(side=tk.LEFT, padx=(8, 0))

        detail = f"시작 후 {self.initial_delay_seconds}초 뒤 첫 캡처, 이후 {self.interval_seconds}초 간격으로 계속 추론"
        ttk.Label(outer, text=detail, foreground="#666666").pack(anchor=tk.W, pady=(14, 0))

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        self.stop_event.clear()
        self.prob_history.clear()
        self.records.clear()
        self.capture_index = 0
        self.current_var.set("-")
        self.average_var.set("-")
        self.count_var.set("0")
        self.run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        log_dir = Path("app_logs")
        log_dir.mkdir(exist_ok=True)
        self.log_path = log_dir / f"{self.run_id}.csv"
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.worker = threading.Thread(target=self.run_loop, daemon=True)
        self.worker.start()

    def stop(self) -> None:
        self.stop_event.set()
        self.status_var.set("종료 중")
        self.stop_button.configure(state=tk.DISABLED)

    def on_close(self) -> None:
        self.stop_event.set()
        self.root.destroy()

    def process_events(self) -> None:
        try:
            while True:
                event, payload = self.event_queue.get_nowait()
                if event == "status":
                    self.status_var.set(str(payload))
                elif event == "prediction":
                    record = payload
                    assert isinstance(record, PredictionRecord)
                    self.records.append(record)
                    self.capture_index = record.capture_index
                    self.count_var.set(str(record.capture_index))
                    self.refresh_display()
                elif event == "finished":
                    self.status_var.set(str(payload))
                    self.start_button.configure(state=tk.NORMAL)
                    self.stop_button.configure(state=tk.DISABLED)
                elif event == "error":
                    self.status_var.set("오류 발생")
                    self.start_button.configure(state=tk.NORMAL)
                    self.stop_button.configure(state=tk.DISABLED)
                    self.current_var.set(str(payload))
        except queue.Empty:
            pass
        self.root.after(100, self.process_events)

    def refresh_display(self) -> None:
        if not self.records:
            return
        latest = self.records[-1]
        show_probability = self.show_probability_var.get()
        self.current_var.set(format_main_prediction(latest.current_top3, show_probability, self.second_threshold))
        self.average_var.set(format_main_prediction(latest.average_top3, show_probability, self.second_threshold))

    def run_loop(self) -> None:
        try:
            if not self.wait_with_countdown(self.initial_delay_seconds):
                self.event_queue.put(("finished", "중지됨"))
                return

            index = 0
            while not self.stop_event.is_set():
                index += 1
                self.event_queue.put(("status", f"{index}번째 캡처 및 추론 중"))
                image, probabilities = self.classifier.capture_and_predict()
                self.prob_history.append(probabilities)
                averaged = self.average_probabilities()
                image_path = self.save_image_if_enabled(image, index)

                record = PredictionRecord(
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                    capture_index=index,
                    image_path=image_path,
                    current_top3=top_predictions(probabilities, self.classifier.idx_to_label, limit=3),
                    average_top3=top_predictions(averaged, self.classifier.idx_to_label, limit=3),
                    probabilities=probabilities,
                    averaged_probabilities=averaged,
                )
                self.append_log(record)
                self.event_queue.put(("prediction", record))

                if not self.wait_with_countdown(self.interval_seconds):
                    self.event_queue.put(("finished", "중지됨"))
                    return

            self.event_queue.put(("finished", "중지됨"))
        except Exception as exc:
            self.event_queue.put(("error", str(exc)))

    def wait_with_countdown(self, seconds: int) -> bool:
        for remaining in range(seconds, 0, -1):
            if self.stop_event.is_set():
                return False
            self.event_queue.put(("status", f"{remaining}초 뒤 캡처"))
            time.sleep(1)
        return not self.stop_event.is_set()

    def average_probabilities(self) -> list[float]:
        count = len(self.prob_history)
        num_classes = len(self.prob_history[0])
        return [sum(probs[idx] for probs in self.prob_history) / count for idx in range(num_classes)]

    def save_image_if_enabled(self, image: Image.Image, index: int) -> str:
        if not self.save_images_var.get():
            return ""
        image_dir = Path("app_logs") / self.run_id / "images"
        image_dir.mkdir(parents=True, exist_ok=True)
        path = image_dir / f"{index:06d}.jpg"
        image.save(path, format="JPEG", quality=90)
        return str(path)

    def append_log(self, record: PredictionRecord) -> None:
        if self.log_path is None:
            return
        labels = [self.classifier.idx_to_label[idx] for idx in range(len(record.probabilities))]
        file_exists = self.log_path.exists()
        with self.log_path.open("a", encoding="utf-8-sig", newline="") as fp:
            fieldnames = [
                "timestamp",
                "capture_index",
                "image_path",
                "top1",
                "top1_prob",
                "top2",
                "top2_prob",
                "top3",
                "top3_prob",
                "avg_top1",
                "avg_top1_prob",
                "avg_top2",
                "avg_top2_prob",
                "avg_top3",
                "avg_top3_prob",
            ]
            fieldnames += [f"prob_{label}" for label in labels]
            fieldnames += [f"avg_prob_{label}" for label in labels]
            writer = csv.DictWriter(fp, fieldnames=fieldnames)
            if not file_exists:
                writer.writeheader()

            row = {"timestamp": record.timestamp, "capture_index": record.capture_index, "image_path": record.image_path}
            for rank, (label, prob) in enumerate(record.current_top3, start=1):
                row[f"top{rank}"] = label
                row[f"top{rank}_prob"] = f"{prob:.6f}"
            for rank, (label, prob) in enumerate(record.average_top3, start=1):
                row[f"avg_top{rank}"] = label
                row[f"avg_top{rank}_prob"] = f"{prob:.6f}"
            for idx, label in enumerate(labels):
                row[f"prob_{label}"] = f"{record.probabilities[idx]:.6f}"
                row[f"avg_prob_{label}"] = f"{record.averaged_probabilities[idx]:.6f}"
            writer.writerow(row)

    def open_log_window(self) -> None:
        window = tk.Toplevel(self.root)
        window.title("추론 로그")
        window.geometry("1100x520")

        frame = ttk.Frame(window, padding=12)
        frame.pack(fill=tk.BOTH, expand=True)

        columns = (
            "index",
            "time",
            "image",
            "label1",
            "prob1",
            "label2",
            "prob2",
            "label3",
            "prob3",
        )
        tree = ttk.Treeview(frame, columns=columns, show="headings", height=18)
        widths = {
            "index": 60,
            "time": 150,
            "image": 180,
            "label1": 120,
            "prob1": 80,
            "label2": 120,
            "prob2": 80,
            "label3": 120,
            "prob3": 80,
        }
        headings = {
            "index": "번호",
            "time": "시간",
            "image": "이미지",
            "label1": "예측 1",
            "prob1": "확률",
            "label2": "예측 2",
            "prob2": "확률",
            "label3": "예측 3",
            "prob3": "확률",
        }
        for column in columns:
            tree.heading(column, text=headings[column])
            anchor = tk.E if column.startswith("prob") else tk.W
            tree.column(column, width=widths[column], anchor=anchor)

        y_scroll = ttk.Scrollbar(frame, orient=tk.VERTICAL, command=tree.yview)
        x_scroll = ttk.Scrollbar(frame, orient=tk.HORIZONTAL, command=tree.xview)
        tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        frame.rowconfigure(0, weight=1)
        frame.columnconfigure(0, weight=1)

        for record in self.records:
            current = list(record.current_top3)
            while len(current) < 3:
                current.append(("", 0.0))
            values = (
                f"{record.capture_index:06d}",
                record.timestamp,
                record.image_path or "(미저장)",
                display_name(current[0][0]) if current[0][0] else "",
                f"{current[0][1]:.3%}" if current[0][0] else "",
                display_name(current[1][0]) if current[1][0] else "",
                f"{current[1][1]:.3%}" if current[1][0] else "",
                display_name(current[2][0]) if current[2][0] else "",
                f"{current[2][1]:.3%}" if current[2][0] else "",
            )
            tree.insert("", tk.END, values=values)

        footer_text = f"총 {len(self.records)}개 추론 결과"
        if self.log_path:
            footer_text += f" | CSV: {self.log_path}"
        ttk.Label(frame, text=footer_text, foreground="#555555").grid(row=2, column=0, sticky=tk.W, pady=(8, 0))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GUI screenshot classifier application.")
    parser.add_argument("--checkpoint", default="models/best_model.pt", help="Path to the model checkpoint.")
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cpu")
    parser.add_argument("--interval", type=int, default=10)
    parser.add_argument("--initial-delay", type=int, default=10)
    parser.add_argument("--smoothing-window", type=int, default=5)
    parser.add_argument("--second-threshold", type=float, default=0.20)
    parser.add_argument("--test-once", action="store_true", help="Load model, predict current screen once, and exit.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint}")
    classifier = ScreenshotClassifier(checkpoint, device_name=args.device)

    if args.test_once:
        image, probabilities = classifier.capture_and_predict()
        del image
        top3 = top_predictions(probabilities, classifier.idx_to_label, limit=3)
        print(f"checkpoint={checkpoint}")
        print(format_ranked_lines(top3, show_probability=True))
        return 0

    root = tk.Tk()
    ClassifierApp(
        root=root,
        classifier=classifier,
        interval_seconds=args.interval,
        initial_delay_seconds=args.initial_delay,
        smoothing_window=args.smoothing_window,
        second_threshold=args.second_threshold,
    )
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
