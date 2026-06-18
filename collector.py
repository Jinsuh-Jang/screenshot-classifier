from __future__ import annotations

import argparse
import csv
import json
import os
import queue
import threading
import time
import tomllib
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import mss
import psutil
import tkinter as tk
import win32gui
import win32process
from PIL import Image
from tkinter import ttk

try:
    import uiautomation as auto
except Exception:
    auto = None


FALLBACK_BROWSER_PROCESSES = {
    "chrome.exe",
    "msedge.exe",
    "brave.exe",
    "vivaldi.exe",
    "opera.exe",
    "firefox.exe",
    "whale.exe",
}


def load_browser_processes() -> set[str]:
    rules_path = Path(__file__).resolve().parent / "configs" / "label_rules.toml"
    if not rules_path.exists():
        return FALLBACK_BROWSER_PROCESSES
    try:
        with rules_path.open("rb") as fp:
            config = tomllib.load(fp)
        return {value.lower() for value in config["settings"]["browser_processes"]}
    except (KeyError, OSError, tomllib.TOMLDecodeError):
        return FALLBACK_BROWSER_PROCESSES


BROWSER_PROCESSES = load_browser_processes()

CSV_FIELDS = [
    "id",
    "timestamp",
    "image_path",
    "active_process",
    "process_path",
    "window_title",
    "window_left",
    "window_top",
    "window_right",
    "window_bottom",
    "url",
    "url_redacted",
    "browser_url_method",
    "monitor_count",
    "screenshot_width",
    "screenshot_height",
]


@dataclass
class ActiveWindow:
    hwnd: int | None
    title: str
    process_name: str
    process_path: str
    rect: tuple[int, int, int, int] | None


@dataclass
class CollectorConfig:
    out: str
    interval: float
    duration: float
    full_url: bool
    image_width: int
    image_height: int
    quality: int


@dataclass
class Sample:
    id: str
    timestamp: str
    image_path: str
    active_process: str
    process_path: str
    window_title: str
    window_left: int | None
    window_top: int | None
    window_right: int | None
    window_bottom: int | None
    url: str
    url_redacted: bool
    browser_url_method: str
    monitor_count: int
    screenshot_width: int
    screenshot_height: int


def safe_filename_timestamp(now: datetime) -> str:
    return now.strftime("%Y%m%d_%H%M%S_%f")


def get_active_window() -> ActiveWindow:
    hwnd = win32gui.GetForegroundWindow()
    if not hwnd:
        return ActiveWindow(None, "", "", "", None)

    title = win32gui.GetWindowText(hwnd) or ""
    _, pid = win32process.GetWindowThreadProcessId(hwnd)

    process_name = ""
    process_path = ""
    try:
        process = psutil.Process(pid)
        process_name = process.name() or ""
        process_path = process.exe() or ""
    except (psutil.Error, OSError):
        pass

    rect = None
    try:
        rect = tuple(int(v) for v in win32gui.GetWindowRect(hwnd))
    except Exception:
        rect = None

    return ActiveWindow(hwnd, title, process_name, process_path, rect)


def is_browser(process_name: str) -> bool:
    return process_name.lower() in BROWSER_PROCESSES


def redact_url(url: str) -> str:
    if not url:
        return ""
    try:
        parts = urlsplit(url)
    except ValueError:
        return url
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def looks_like_url(value: str) -> bool:
    value = value.strip()
    if not value:
        return False
    if value.startswith(("http://", "https://", "file://")):
        return True
    if "." in value and " " not in value:
        return True
    return False


def normalize_url(value: str) -> str:
    value = value.strip()
    if not value:
        return ""
    if value.startswith(("http://", "https://", "file://")):
        return value
    if "." in value and " " not in value:
        return f"https://{value}"
    return value


def get_browser_url_from_uia(hwnd: int | None) -> tuple[str, str]:
    if auto is None or hwnd is None:
        return "", ""

    try:
        window = auto.ControlFromHandle(hwnd)
    except Exception:
        return "", ""

    queue: list[Any] = []
    try:
        queue = list(window.GetChildren())
    except Exception:
        pass

    candidates: list[str] = []
    seen = 0
    while queue and seen < 250:
        seen += 1
        control = queue.pop(0)
        try:
            control_type = getattr(control, "ControlTypeName", "")
            name = getattr(control, "Name", "") or ""
            class_name = getattr(control, "ClassName", "") or ""
        except Exception:
            control_type = ""
            name = ""
            class_name = ""

        if control_type == "EditControl" or "edit" in class_name.lower():
            value = ""
            try:
                value = control.GetValuePattern().Value or ""
            except Exception:
                try:
                    value = control.GetLegacyIAccessiblePattern().Value or ""
                except Exception:
                    value = ""
            text = value or name
            if looks_like_url(text):
                candidates.append(normalize_url(text))

        try:
            queue.extend(control.GetChildren())
        except Exception:
            pass

    if candidates:
        return candidates[0], "uiautomation"
    return "", ""


def capture_screen() -> tuple[Image.Image, int, int, int]:
    with mss.mss() as sct:
        monitor = sct.monitors[0]
        shot = sct.grab(monitor)
        image = Image.frombytes("RGB", shot.size, shot.rgb)
        monitor_count = max(0, len(sct.monitors) - 1)
        return image, monitor_count, int(image.width), int(image.height)


def ensure_csv_header(path: Path) -> None:
    if path.exists() and path.stat().st_size > 0:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
        writer.writeheader()


def append_sample(sample: Sample, csv_path: Path, jsonl_path: Path | None = None) -> None:
    record = asdict(sample)
    ensure_csv_header(csv_path)
    with csv_path.open("a", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=CSV_FIELDS)
        writer.writerow(record)
    if jsonl_path is not None:
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as fp:
            fp.write(json.dumps(record, ensure_ascii=False) + "\n")


def collect_once(config: CollectorConfig) -> Sample:
    now = datetime.now()
    sample_id = safe_filename_timestamp(now)
    day = now.strftime("%Y-%m-%d")
    day_dir = Path(config.out).resolve() / day
    image_dir = day_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    active = get_active_window()
    url = ""
    url_method = ""
    if is_browser(active.process_name):
        url, url_method = get_browser_url_from_uia(active.hwnd)

    url_redacted = False
    if url and not config.full_url:
        redacted = redact_url(url)
        url_redacted = redacted != url
        url = redacted

    image, monitor_count, original_width, original_height = capture_screen()
    resized = image.resize((config.image_width, config.image_height), Image.Resampling.LANCZOS)
    image_path = image_dir / f"{sample_id}.jpg"
    resized.save(image_path, format="JPEG", quality=config.quality, optimize=True)

    rel_image_path = os.path.relpath(image_path, day_dir)
    left, top, right, bottom = active.rect or (None, None, None, None)

    return Sample(
        id=sample_id,
        timestamp=now.isoformat(timespec="milliseconds"),
        image_path=rel_image_path,
        active_process=active.process_name,
        process_path=active.process_path,
        window_title=active.title,
        window_left=left,
        window_top=top,
        window_right=right,
        window_bottom=bottom,
        url=url,
        url_redacted=url_redacted,
        browser_url_method=url_method,
        monitor_count=monitor_count,
        screenshot_width=original_width,
        screenshot_height=original_height,
    )


class CollectorApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.event_queue: queue.Queue[tuple[str, object]] = queue.Queue()
        self.stop_event = threading.Event()
        self.worker: threading.Thread | None = None
        self.captured = 0
        self.started_at = 0.0

        self.out_var = tk.StringVar(value="data")
        self.interval_var = tk.StringVar(value="10")
        self.duration_var = tk.StringVar(value="0")
        self.full_url_var = tk.BooleanVar(value=True)
        self.width_var = tk.StringVar(value="384")
        self.height_var = tk.StringVar(value="216")
        self.quality_var = tk.StringVar(value="90")
        self.status_var = tk.StringVar(value="대기 중")
        self.count_var = tk.StringVar(value="0")
        self.latest_var = tk.StringVar(value="-")

        self._build_ui()
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self.root.after(100, self.process_events)

    def _build_ui(self) -> None:
        self.root.title("Screenshot Data Collector")
        self.root.geometry("780x640")
        self.root.minsize(720, 580)

        outer = ttk.Frame(self.root, padding=18)
        outer.pack(fill=tk.BOTH, expand=True)

        ttk.Label(outer, text="스크린샷 데이터 수집기", font=("Segoe UI", 18, "bold")).pack(anchor=tk.W)

        settings = ttk.LabelFrame(outer, text="설정", padding=12)
        settings.pack(fill=tk.X, pady=(16, 12))

        self.setting_widgets: list[tk.Widget] = []
        self._entry(settings, "저장 폴더", self.out_var, 0, width=32)
        self._entry(settings, "캡처 간격(초)", self.interval_var, 1, width=12)
        self._entry(settings, "수집 시간(분, 0=무제한)", self.duration_var, 2, width=12)
        self._entry(settings, "이미지 너비", self.width_var, 3, width=12)
        self._entry(settings, "이미지 높이", self.height_var, 4, width=12)
        self._entry(settings, "JPG 품질", self.quality_var, 5, width=12)

        full_url = ttk.Checkbutton(settings, text="상세 링크 저장", variable=self.full_url_var)
        full_url.grid(row=6, column=1, sticky=tk.W, pady=(8, 0))
        self.setting_widgets.append(full_url)

        info = ttk.Frame(outer)
        info.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(info, text="상태", width=12).grid(row=0, column=0, sticky=tk.W)
        ttk.Label(info, textvariable=self.status_var, font=("Segoe UI", 11, "bold")).grid(row=0, column=1, sticky=tk.W)
        ttk.Label(info, text="수집 개수", width=12).grid(row=1, column=0, sticky=tk.W, pady=(6, 0))
        ttk.Label(info, textvariable=self.count_var).grid(row=1, column=1, sticky=tk.W, pady=(6, 0))

        latest = ttk.LabelFrame(outer, text="최근 수집", padding=12)
        latest.pack(fill=tk.BOTH, expand=True, pady=(0, 12))
        ttk.Label(latest, textvariable=self.latest_var, font=("Consolas", 10), justify=tk.LEFT, wraplength=630).pack(anchor=tk.W)

        controls = ttk.Frame(outer)
        controls.pack(fill=tk.X)
        self.start_button = ttk.Button(controls, text="시작", command=self.start)
        self.start_button.pack(side=tk.LEFT)
        self.stop_button = ttk.Button(controls, text="종료", command=self.stop, state=tk.DISABLED)
        self.stop_button.pack(side=tk.LEFT, padx=(8, 0))

        ttk.Label(
            outer,
            text="날짜별 폴더에 384x216 JPG와 metadata.csv를 누적 저장합니다.",
            foreground="#666666",
        ).pack(anchor=tk.W, pady=(12, 0))

    def _entry(self, parent: ttk.Frame, label: str, variable: tk.StringVar, row: int, width: int) -> None:
        ttk.Label(parent, text=label, width=22).grid(row=row, column=0, sticky=tk.W, pady=3)
        entry = ttk.Entry(parent, textvariable=variable, width=width)
        entry.grid(row=row, column=1, sticky=tk.W, pady=3)
        self.setting_widgets.append(entry)

    def read_config(self) -> CollectorConfig:
        interval = max(0.1, float(self.interval_var.get()))
        duration_minutes = max(0.0, float(self.duration_var.get()))
        width = max(1, int(self.width_var.get()))
        height = max(1, int(self.height_var.get()))
        quality = min(100, max(1, int(self.quality_var.get())))
        return CollectorConfig(
            out=self.out_var.get().strip() or "data",
            interval=interval,
            duration=duration_minutes * 60,
            full_url=self.full_url_var.get(),
            image_width=width,
            image_height=height,
            quality=quality,
        )

    def set_settings_enabled(self, enabled: bool) -> None:
        state = tk.NORMAL if enabled else tk.DISABLED
        for widget in self.setting_widgets:
            widget.configure(state=state)

    def start(self) -> None:
        if self.worker and self.worker.is_alive():
            return
        try:
            config = self.read_config()
        except ValueError as exc:
            self.status_var.set(f"설정 오류: {exc}")
            return

        self.stop_event.clear()
        self.captured = 0
        self.started_at = time.monotonic()
        self.count_var.set("0")
        self.latest_var.set("-")
        self.set_settings_enabled(False)
        self.start_button.configure(state=tk.DISABLED)
        self.stop_button.configure(state=tk.NORMAL)
        self.worker = threading.Thread(target=self.run_loop, args=(config,), daemon=True)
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
                elif event == "sample":
                    sample = payload
                    assert isinstance(sample, Sample)
                    self.captured += 1
                    self.count_var.set(str(self.captured))
                    url_line = f"\nurl={sample.url}" if sample.url else ""
                    self.latest_var.set(
                        f"{sample.timestamp}\n"
                        f"process={sample.active_process}\n"
                        f"title={sample.window_title[:120]}"
                        f"{url_line}\n"
                        f"image={sample.image_path}"
                    )
                elif event == "finished":
                    self.status_var.set(str(payload))
                    self.set_settings_enabled(True)
                    self.start_button.configure(state=tk.NORMAL)
                    self.stop_button.configure(state=tk.DISABLED)
                elif event == "error":
                    self.status_var.set(f"오류: {payload}")
                    self.set_settings_enabled(True)
                    self.start_button.configure(state=tk.NORMAL)
                    self.stop_button.configure(state=tk.DISABLED)
        except queue.Empty:
            pass
        self.root.after(100, self.process_events)

    def run_loop(self, config: CollectorConfig) -> None:
        try:
            self.event_queue.put(("status", "수집 중"))
            started = time.monotonic()
            while not self.stop_event.is_set():
                sample = collect_once(config)
                sample_time = datetime.fromisoformat(sample.timestamp)
                day_dir = Path(config.out).resolve() / sample_time.strftime("%Y-%m-%d")
                append_sample(sample, day_dir / "metadata.csv", day_dir / "metadata.jsonl")
                self.event_queue.put(("sample", sample))

                if config.duration > 0 and time.monotonic() - started >= config.duration:
                    break

                if not self.wait_interval(config.interval):
                    break
            self.event_queue.put(("finished", "중지됨" if self.stop_event.is_set() else "완료"))
        except Exception as exc:
            self.event_queue.put(("error", str(exc)))

    def wait_interval(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.stop_event.is_set():
                return False
            remaining = max(0, end - time.monotonic())
            self.event_queue.put(("status", f"수집 중 | 다음 캡처 {remaining:.0f}초"))
            time.sleep(min(1.0, remaining))
        return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect screenshots plus active-window metadata.")
    parser.add_argument("--gui", action="store_true", default=True)
    parser.add_argument("--no-gui", action="store_true", help="Run without GUI.")
    parser.add_argument("--out", default="data")
    parser.add_argument("--interval", type=float, default=10.0)
    parser.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds. 0 means unlimited.")
    parser.add_argument("--full-url", action="store_true", default=True)
    parser.add_argument("--redact-url", dest="full_url", action="store_false")
    parser.add_argument("--image-width", type=int, default=384)
    parser.add_argument("--image-height", type=int, default=216)
    parser.add_argument("--quality", type=int, default=90)
    parser.add_argument("--once", action="store_true")
    return parser.parse_args()


def run_cli(args: argparse.Namespace) -> int:
    config = CollectorConfig(
        out=args.out,
        interval=args.interval,
        duration=0.0 if args.once else args.duration,
        full_url=args.full_url,
        image_width=args.image_width,
        image_height=args.image_height,
        quality=args.quality,
    )
    count = 0
    started = time.monotonic()
    print(f"Collecting to {Path(config.out).resolve()}")
    while True:
        sample = collect_once(config)
        sample_time = datetime.fromisoformat(sample.timestamp)
        day_dir = Path(config.out).resolve() / sample_time.strftime("%Y-%m-%d")
        append_sample(sample, day_dir / "metadata.csv", day_dir / "metadata.jsonl")
        count += 1
        print(f"[{count}] {sample.timestamp} {sample.active_process} {sample.image_path}")

        if args.once:
            break
        if config.duration > 0 and time.monotonic() - started >= config.duration:
            break
        time.sleep(config.interval)
    return 0


def main() -> int:
    args = parse_args()
    if args.no_gui:
        return run_cli(args)

    root = tk.Tk()
    CollectorApp(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
