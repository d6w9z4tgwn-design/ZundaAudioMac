"""File conversion window."""
import json
import os
import signal
from pathlib import Path
import queue
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .config import load
from .voice_models import DEFAULT, registered


def show(config_path):
    root = tk.Tk()
    root.title("ZundaAudio ファイル変換")
    root.geometry("760x530")
    frame = ttk.Frame(root, padding=20)
    frame.pack(fill="both", expand=True)
    frame.columnconfigure(1, weight=1)
    source, target = tk.StringVar(), tk.StringVar()
    profile, selected, pitch = tk.StringVar(value="高品質"), tk.StringVar(), tk.IntVar(value=0)
    status = tk.StringVar(value="音声ファイルまたはURLと保存先を指定してください")
    profiles = {"高品質": config_path.with_name("quality.toml"), "ライブ": config_path,
                "デュエット": config_path.with_name("duet.toml")}
    profiles = {name: path for name, path in profiles.items() if path.is_file()}
    if "高品質" not in profiles:
        profile.set(next(iter(profiles)))
    _, models = load(profiles[profile.get()])
    voices = registered(models)
    labels = {f"{voice.name} · {voice.rate // 1000} kHz · {voice.key[:7]}": voice.key for voice in voices}
    selected.set(next(label for label, key in labels.items() if key == DEFAULT))

    def pick_source():
        path = filedialog.askopenfilename(title="変換する音声ファイルを選択")
        if path:
            source.set(path)
            target.set(str(Path(path).with_name(Path(path).stem + "_zunda.wav")))

    def pick_target():
        path = filedialog.asksaveasfilename(title="保存先を選択", defaultextension=".wav",
                                            filetypes=[("WAV", "*.wav")])
        if path:
            target.set(path)

    for row, label, variable, command in ((0, "ファイルまたはURL", source, pick_source),
                                           (1, "保存先", target, pick_target)):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=8)
        ttk.Entry(frame, textvariable=variable).grid(row=row, column=1, sticky="ew", padx=8)
        ttk.Button(frame, text="選択…", command=command).grid(row=row, column=2)
    for row, label, variable, values in ((2, "処理設定", profile, tuple(profiles)),
                                          (3, "歌声モデル", selected, tuple(labels))):
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", pady=8)
        ttk.Combobox(frame, textvariable=variable, values=values, state="readonly").grid(
            row=row, column=1, sticky="ew", padx=8)
    ttk.Label(frame, text="曲全体の移調").grid(row=4, column=0, sticky="w", pady=8)
    pitch_controls = ttk.Frame(frame)
    pitch_controls.grid(row=4, column=1, sticky="w", padx=8)
    pitch_box = ttk.Combobox(pitch_controls, textvariable=pitch, values=tuple(range(-12, 13)),
                             state="readonly", width=5)
    pitch_box.pack(side="left")
    ttk.Label(pitch_controls, text="半音（0は原曲キー）").pack(side="left", padx=(10, 0))
    ttk.Label(frame, textvariable=status, wraplength=600).grid(row=6, columnspan=3, sticky="w", pady=12)
    log = tk.Text(frame, height=7, state="disabled", wrap="word")
    log.grid(row=7, columnspan=3, sticky="nsew")
    frame.rowconfigure(7, weight=1)
    events = queue.Queue()
    child = None

    def start():
        nonlocal child
        try:
            steps = int(pitch_box.get())
            if not -12 <= steps <= 12:
                raise ValueError("移調量は−12〜＋12半音の範囲で指定してください")
            from urllib.parse import urlsplit

            input_value = source.get().strip()
            parsed = urlsplit(input_value)
            is_url = parsed.scheme in ("http", "https") and bool(parsed.netloc)
            if not is_url and not Path(input_value).is_file():
                raise ValueError("入力ファイルまたは http・https のURLを指定してください")
            if not target.get():
                raise ValueError("保存先を指定してください")
            if Path(target.get()).exists():
                raise ValueError("保存先のファイルが既に存在します。別の名前を指定してください")
            command = [sys.executable, "-u", "-m", "zundaaudiomac.cli", "--config", str(profiles[profile.get()]),
                       "render", input_value, target.get(), "--model", labels[selected.get()], "--semitones", str(steps)]
            if is_url:
                command.append("--url")
            child = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                     text=True, encoding="utf-8", errors="replace", start_new_session=True)
        except (ValueError, OSError) as error:
            messagebox.showerror("変換を開始できません", str(error))
            return
        button.state(["disabled"])
        status.set("音声を取得して変換中です" if is_url else "変換中です")

        def collect():
            for line in child.stdout:
                events.put(line.rstrip())
            events.put(child.wait())
        threading.Thread(target=collect, daemon=True).start()

    def update():
        while True:
            try:
                item = events.get_nowait()
            except queue.Empty:
                break
            if isinstance(item, int):
                button.state(["!disabled"])
                status.set("変換が完了しました" if item == 0 else "変換に失敗しました。下のログを確認してください")
            else:
                try:
                    info = json.loads(item)
                    item = f"処理中 · {info['chunk']} 区間" if "chunk" in info else item
                except (ValueError, TypeError):
                    pass
                log.configure(state="normal")
                log.insert("end", item + "\n")
                log.see("end")
                log.configure(state="disabled")
        root.after(150, update)

    def close():
        if child and child.poll() is None:
            if not messagebox.askyesno("処理中", "処理を中止して閉じますか？"):
                return
            try:
                os.killpg(child.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        root.destroy()

    button = ttk.Button(frame, text="変換して保存", command=start)
    button.grid(row=5, columnspan=3, sticky="w", pady=8)
    root.protocol("WM_DELETE_WINDOW", close)
    root.after(150, update)
    root.mainloop()
