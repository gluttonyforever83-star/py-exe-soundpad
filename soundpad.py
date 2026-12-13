#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Soundpad с маршрутизацией в виртуальный кабель, микшированием микрофона,
Bass Boost / Перегрузом (numpy + hard clip) и глобальными горячими клавишами.

Установка:
    pip install customtkinter sounddevice numpy soundfile keyboard

Опционально (если какой-то mp3 не читается через soundfile):
    pip install pydub   (+ установленный ffmpeg в PATH)

Запуск:  python soundpad.py
(Если игра запущена от администратора — запусти скрипт тоже от администратора,
иначе глобальные клавиши в ней могут не ловиться.)
"""

import json
import queue
import sys
import threading
import time
from collections import deque
from pathlib import Path
from tkinter import filedialog, messagebox
import tkinter as tk

import numpy as np
import sounddevice as sd
import soundfile as sf
import customtkinter as ctk
import keyboard

# ----------------------------------------------------------------------------
# Константы и конфиг
# ----------------------------------------------------------------------------
BASE_DIR = Path(sys.executable).parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
CONFIG_PATH = BASE_DIR / "config.json"

GRID = 4
SLOTS = GRID * GRID
DEFAULT_LABEL = "(по умолчанию)"
NONE_LABEL = "(не использовать)"

COLOR_EMPTY = "#2a2a2e"
COLOR_EMPTY_HOVER = "#36363c"
COLOR_FILLED = "#2b5fa8"
COLOR_FILLED_HOVER = "#3774c9"
COLOR_BASS = "#a83232"
COLOR_BASS_HOVER = "#c94040"
COLOR_FLASH = "#2fa572"


def default_config():
    return {
        "out_device": DEFAULT_LABEL,
        "mic_device": NONE_LABEL,
        "mon_device": DEFAULT_LABEL,
        "monitor": False,
        "volume": 80,
        "mic_volume": 100,
        "bass": 0,
        "bass_global": False,
        "stop_hotkey": "",
        "slots": [{"name": "", "path": "", "hotkey": "", "bass": False} for _ in range(SLOTS)],
    }


def load_config():
    cfg = default_config()
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k, v in data.items():
            if k != "slots":
                cfg[k] = v
        for i, s in enumerate(data.get("slots", [])[:SLOTS]):
            if isinstance(s, dict):
                cfg["slots"][i].update({k: s[k] for k in ("name", "path", "hotkey", "bass") if k in s})
    except FileNotFoundError:
        pass
    except Exception as e:
        print("Не удалось прочитать config.json:", e)
    return cfg


# ----------------------------------------------------------------------------
# Загрузка звуков
# ----------------------------------------------------------------------------
def resample(x, sr_in, sr_out):
    if sr_in == sr_out or len(x) < 2:
        return x
    n_out = max(1, int(round(len(x) * sr_out / sr_in)))
    src = np.arange(len(x), dtype=np.float64)
    dst = np.linspace(0, len(x) - 1, n_out)
    out = np.empty((n_out, x.shape[1]), dtype=np.float32)
    for c in range(x.shape[1]):
        out[:, c] = np.interp(dst, src, x[:, c])
    return out


def read_audio(path):
    """Возвращает (float32 массив [N, ch], samplerate)."""
    try:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return data, sr
    except Exception as first_error:
        try:
            from pydub import AudioSegment  # fallback (нужен ffmpeg)
            seg = AudioSegment.from_file(str(path))
            arr = np.array(seg.get_array_of_samples()).astype(np.float32)
            arr /= float(1 << (8 * seg.sample_width - 1))
            arr = arr.reshape(-1, seg.channels)
            return arr, seg.frame_rate
        except Exception:
            raise first_error


def load_stereo(path, sr):
    data, file_sr = read_audio(path)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    data = resample(data, file_sr, sr)
    data = np.nan_to_num(data).astype(np.float32, copy=False)
    return np.ascontiguousarray(data)


# ----------------------------------------------------------------------------
# Кольцевой буфер
# ----------------------------------------------------------------------------
class Ring:
    def __init__(self, channels, max_frames):
        self.ch = channels
        self.max = max_frames
        self.dq = deque()
        self.count = 0
        self.lock = threading.Lock()

    def push(self, a):
        with self.lock:
            self.dq.append(np.array(a, dtype=np.float32, copy=True))
            self.count += len(a)
            while self.count > self.max and self.dq:
                self.count -= len(self.dq.popleft())

    def pop(self, n):
        out = np.zeros((n, self.ch), dtype=np.float32)
        with self.lock:
            filled = 0
            while filled < n and self.dq:
                blk = self.dq[0]
                take = min(len(blk), n - filled)
                out[filled:filled + take] = blk[:take]
                if take == len(blk):
                    self.dq.popleft()
                else:
                    self.dq[0] = blk[take:]
                filled += take
                self.count -= take
        return out

    def clear(self):
        with self.lock:
            self.dq.clear()
            self.count = 0


class Voice:
    __slots__ = ("slot", "data", "pos", "bass")

    def __init__(self, slot, data, bass):
        self.slot = slot
        self.data = data
        self.pos = 0
        self.bass = bass


# ----------------------------------------------------------------------------
# Аудиодвижок
# ----------------------------------------------------------------------------
class AudioEngine:
    BLOCK = 1024

    def __init__(self):
        self.lock = threading.Lock()
        self.voices = []
        self.cache = {}  # path -> (sr, data)
        self.cache_lock = threading.Lock()
        self.sr = 44100

        self.volume = 0.8
        self.mic_volume = 1.0
        self.bass_amount = 0.0      # 0.0 .. 5.0  (0% .. 500%)
        self.bass_global = False

        self.mic_enabled = False
        self.monitor_enabled = False

        self.out_stream = None
        self.mic_stream = None
        self.mon_stream = None
        self.out_ch = 2
        self.mon_ch = 2

        self.mic_ring = Ring(1, 1)
        self.mon_ring = Ring(2, 1)

    # ---------- потоки ----------
    def _extra(self, info):
        try:
            api = sd.query_hostapis(info["hostapi"])["name"]
            if "WASAPI" in api and hasattr(sd, "WasapiSettings"):
                return sd.WasapiSettings(auto_convert=True)
        except Exception:
            pass
        return None

    def close_streams(self):
        for name in ("out_stream", "mic_stream", "mon_stream"):
            s = getattr(self, name)
            if s is not None:
                try:
                    s.abort()
                except Exception:
                    pass
                try:
                    s.close()
                except Exception:
                    pass
                setattr(self, name, None)
        self.mic_enabled = False

    def start(self, out_dev, mic_sel, mon_dev, monitor_on):
        """out_dev/mon_dev: индекс или None (по умолчанию). mic_sel: 'off' | None | индекс."""
        self.close_streams()
        errors = []

        try:
            info = sd.query_devices(out_dev, "output")
        except Exception as e:
            return [f"Выходное устройство недоступно: {e}"]

        new_sr = int(info["default_samplerate"])
        if new_sr != self.sr:
            self.stop_all()
            with self.cache_lock:
                self.cache.clear()
        self.sr = new_sr
        self.mic_ring = Ring(1, int(self.sr * 0.3))
        self.mon_ring = Ring(2, int(self.sr * 0.3))
        self.out_ch = 2 if info["max_output_channels"] >= 2 else 1

        # Микрофон
        if mic_sel != "off":
            try:
                minfo = sd.query_devices(mic_sel, "input")
                self.mic_stream = sd.InputStream(
                    samplerate=self.sr, device=mic_sel, channels=1, dtype="float32",
                    blocksize=self.BLOCK, latency="low", callback=self._in_cb,
                    extra_settings=self._extra(minfo))
                self.mic_stream.start()
                self.mic_enabled = True
            except Exception as e:
                self.mic_stream = None
                errors.append(f"Микрофон: {e}")

        # Основной выход
        try:
            self.out_stream = sd.OutputStream(
                samplerate=self.sr, device=out_dev, channels=self.out_ch, dtype="float32",
                blocksize=self.BLOCK, latency="low", callback=self._out_cb,
                extra_settings=self._extra(info))
            self.out_stream.start()
        except Exception as e:
            self.out_stream = None
            errors.append(f"Основной выход: {e}")

        # Мониторинг (наушники)
        self.monitor_enabled = False
        if monitor_on:
            try:
                minfo = sd.query_devices(mon_dev, "output")
                self.mon_ch = 2 if minfo["max_output_channels"] >= 2 else 1
                self.mon_stream = sd.OutputStream(
                    samplerate=self.sr, device=mon_dev, channels=self.mon_ch, dtype="float32",
                    blocksize=self.BLOCK, latency="low", callback=self._mon_cb,
                    extra_settings=self._extra(minfo))
                self.monitor_enabled = True
                self.mon_stream.start()
            except Exception as e:
                self.monitor_enabled = False
                self.mon_stream = None
                errors.append(f"Наушники: {e}")
        return errors

    # ---------- колбэки ----------
    def _in_cb(self, indata, frames, time_info, status):
        try:
            self.mic_ring.push(indata[:, :1])
        except Exception:
            pass

    def _out_cb(self, outdata, frames, time_info, status):
        try:
            sfx = self._mix(frames)
            out = sfx.copy()
            if self.mic_enabled:
                out += self.mic_ring.pop(frames) * self.mic_volume  # (n,1) -> broadcast на 2 канала
            if self.monitor_enabled:
                self.mon_ring.push(sfx)
            np.nan_to_num(out, copy=False)
            np.clip(out, -1.0, 1.0, out=out)  # финальный лимитер — защита драйвера
            if self.out_ch == 2:
                outdata[:] = out
            else:
                outdata[:, 0] = out.mean(axis=1)
        except Exception:
            outdata.fill(0)

    def _mon_cb(self, outdata, frames, time_info, status):
        try:
            if not self.monitor_enabled:
                outdata.fill(0)
                return
            out = self.mon_ring.pop(frames)
            if self.mon_ch == 2:
                outdata[:] = out
            else:
                outdata[:, 0] = out.mean(axis=1)
        except Exception:
            outdata.fill(0)

    # ---------- микширование и эффект ----------
    def _effect(self, v, n, a):
        """Bass boost + гейн + жёсткий клиппинг. a = 0..5."""
        N = max(4, int(self.sr / 800))  # скользящее среднее ~ lowpass ~350 Гц
        pos = v.pos
        start = pos - (N - 1)
        x = v.data[pos:pos + n]
        if start >= 0:
            seg = v.data[start:pos + n]
        else:
            seg = np.concatenate((np.zeros((-start, 2), np.float32), v.data[0:pos + n]))
        c = np.zeros((len(seg) + 1, 2), dtype=np.float64)
        np.cumsum(seg, axis=0, out=c[1:])
        low = ((c[N:] - c[:-N]) / N).astype(np.float32)   # низкие частоты
        y = (x + low * (a * 5.0)) * (1.0 + a * 4.0)        # задираем бас и общий гейн
        np.clip(y, -1.0, 1.0, out=y)                       # жёсткий клиппинг = хрип/перегруз
        return y

    def _mix(self, frames):
        mix = np.zeros((frames, 2), dtype=np.float32)
        amount = self.bass_amount
        glob = self.bass_global
        with self.lock:
            if not self.voices:
                return mix
            alive = []
            for v in self.voices:
                total = len(v.data)
                n = min(frames, total - v.pos)
                if n > 0:
                    if amount > 0 and (glob or v.bass):
                        seg = self._effect(v, n, amount)
                    else:
                        seg = v.data[v.pos:v.pos + n]
                    mix[:n] += seg
                    v.pos += n
                if v.pos < total:
                    alive.append(v)
            self.voices = alive
        mix *= self.volume
        np.clip(mix, -1.0, 1.0, out=mix)
        return mix

    # ---------- управление звуками ----------
    def is_cached(self, path):
        with self.cache_lock:
            c = self.cache.get(path)
            return c is not None and c[0] == self.sr

    def get_sound(self, path):
        sr = self.sr
        with self.cache_lock:
            c = self.cache.get(path)
            if c is not None and c[0] == sr:
                return c[1]
        data = load_stereo(path, sr)
        with self.cache_lock:
            self.cache[path] = (sr, data)
        return data

    def play(self, slot, path, bass):
        data = self.get_sound(path)
        if self.out_stream is None:
            raise RuntimeError("Аудиопоток не запущен — проверь выбор устройств")
        with self.lock:
            self.voices = [v for v in self.voices if v.slot != slot]
            self.voices.append(Voice(slot, data, bass))

    def stop_all(self):
        with self.lock:
            self.voices = []
        self.mon_ring.clear()


# ----------------------------------------------------------------------------
# Диалог настройки слота (ПКМ)
# ----------------------------------------------------------------------------
class SlotDialog(ctk.CTkToplevel):
    def __init__(self, app, idx):
        super().__init__(app)
        self.app = app
        self.idx = idx
        slot = app.cfg["slots"][idx]

        self.title(f"Слот {idx + 1}")
        self.geometry("500x290")
        self.resizable(False, False)
        self.transient(app)

        self.name_var = tk.StringVar(value=slot["name"])
        self.path_var = tk.StringVar(value=slot["path"])
        self.hotkey_var = tk.StringVar(value=slot["hotkey"])
        self.bass_var = tk.BooleanVar(value=bool(slot["bass"]))

        self.columnconfigure(1, weight=1)

        ctk.CTkLabel(self, text="Название:").grid(row=0, column=0, padx=12, pady=(18, 8), sticky="w")
        ctk.CTkEntry(self, textvariable=self.name_var).grid(
            row=0, column=1, columnspan=2, padx=12, pady=(18, 8), sticky="ew")

        ctk.CTkLabel(self, text="Аудиофайл:").grid(row=1, column=0, padx=12, pady=8, sticky="w")
        ctk.CTkEntry(self, textvariable=self.path_var).grid(row=1, column=1, padx=(12, 6), pady=8, sticky="ew")
        ctk.CTkButton(self, text="Обзор…", width=80, command=self.browse).grid(row=1, column=2, padx=(0, 12), pady=8)

        ctk.CTkLabel(self, text="Горячая клавиша:").grid(row=2, column=0, padx=12, pady=8, sticky="w")
        self.hk_label = ctk.CTkLabel(self, textvariable=self.hotkey_var, anchor="w")
        self.hk_label.grid(row=2, column=1, padx=12, pady=8, sticky="ew")
        hk_btns = ctk.CTkFrame(self, fg_color="transparent")
        hk_btns.grid(row=2, column=2, padx=(0, 12), pady=8)
        self.rec_btn = ctk.CTkButton(hk_btns, text="Записать", width=80, command=self.record_hotkey)
        self.rec_btn.pack(side="left")
        ctk.CTkButton(hk_btns, text="✕", width=30, fg_color="#444", hover_color="#666",
                      command=lambda: self.hotkey_var.set("")).pack(side="left", padx=(4, 0))

        ctk.CTkCheckBox(self, text="Бас-буст / перегруз для этой кнопки", variable=self.bass_var).grid(
            row=3, column=0, columnspan=3, padx=12, pady=12, sticky="w")

        btns = ctk.CTkFrame(self, fg_color="transparent")
        btns.grid(row=4, column=0, columnspan=3, pady=(10, 12))
        ctk.CTkButton(btns, text="Сохранить", width=120, command=self.save).pack(side="left", padx=6)
        ctk.CTkButton(btns, text="Очистить слот", width=120, fg_color="#7a2b2b", hover_color="#9a3939",
                      command=self.clear_slot).pack(side="left", padx=6)
        ctk.CTkButton(btns, text="Отмена", width=100, fg_color="#444", hover_color="#666",
                      command=self.destroy).pack(side="left", padx=6)

        self.after(150, self._grab)

    def _grab(self):
        try:
            self.grab_set()
            self.focus_force()
        except Exception:
            pass

    def browse(self):
        p = filedialog.askopenfilename(
            parent=self, title="Выбери аудиофайл",
            filetypes=[("Аудио", "*.mp3 *.wav *.ogg"), ("Все файлы", "*.*")])
        if p:
            self.path_var.set(p)
            if not self.name_var.get().strip():
                self.name_var.set(Path(p).stem)

    def record_hotkey(self):
        self.rec_btn.configure(state="disabled", text="Жми…")
        self.hotkey_var.set("нажми сочетание (Esc — отмена)")
        previous = self.app.cfg["slots"][self.idx]["hotkey"]

        def done(hk):
            try:
                self.hotkey_var.set(hk if hk else previous)
                self.rec_btn.configure(state="normal", text="Записать")
            except tk.TclError:
                pass

        self.app.capture_hotkey(done)

    def save(self):
        hk = self.hotkey_var.get().strip()
        if hk.startswith("нажми"):
            hk = ""
        slot = self.app.cfg["slots"][self.idx]
        slot["name"] = self.name_var.get().strip()
        slot["path"] = self.path_var.get().strip()
        slot["hotkey"] = hk
        slot["bass"] = bool(self.bass_var.get())
        self.app.save_config()
        self.app.refresh_button(self.idx)
        self.app.register_hotkeys()
        self.app.preload_async()
        self.destroy()

    def clear_slot(self):
        self.app.cfg["slots"][self.idx] = {"name": "", "path": "", "hotkey": "", "bass": False}
        self.app.save_config()
        self.app.refresh_button(self.idx)
        self.app.register_hotkeys()
        self.destroy()


# ----------------------------------------------------------------------------
# Главное окно
# ----------------------------------------------------------------------------
class App(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("Soundpad")
        self.geometry("960x860")
        self.minsize(820, 760)

        self.cfg = load_config()
        self.engine = AudioEngine()
        self.ui_queue = queue.Queue()
        self.save_job = None
        self.capturing = False
        self.last_fire = {}

        self.out_map, self.in_map = {}, {}
        self.buttons = []

        self.engine.volume = self.cfg["volume"] / 100.0
        self.engine.mic_volume = self.cfg["mic_volume"] / 100.0
        self.engine.bass_amount = self.cfg["bass"] / 100.0
        self.engine.bass_global = bool(self.cfg["bass_global"])

        self.build_ui()
        self.scan_devices()
        self.apply_audio()
        self.register_hotkeys()
        self.preload_async()

        self.protocol("WM_DELETE_WINDOW", self.on_close)
        self.after(30, self._poll)

    # ---------- очередь для вызовов из других потоков ----------
    def call_ui(self, fn):
        self.ui_queue.put(fn)

    def _poll(self):
        try:
            while True:
                fn = self.ui_queue.get_nowait()
                try:
                    fn()
                except Exception as e:
                    print("UI error:", e)
        except queue.Empty:
            pass
        self.after(30, self._poll)

    def set_status(self, text):
        self.call_ui(lambda: self.status.configure(text=text))

    # ---------- интерфейс ----------
    def build_ui(self):
        self.columnconfigure(0, weight=1)
        self.rowconfigure(2, weight=1)

        # Устройства
        dev = ctk.CTkFrame(self, corner_radius=12)
        dev.grid(row=0, column=0, padx=14, pady=(14, 6), sticky="ew")
        dev.columnconfigure(1, weight=1)

        self.out_var = tk.StringVar(value=self.cfg["out_device"])
        self.mic_var = tk.StringVar(value=self.cfg["mic_device"])
        self.mon_var_dev = tk.StringVar(value=self.cfg["mon_device"])
        self.mon_var = tk.BooleanVar(value=bool(self.cfg["monitor"]))

        ctk.CTkLabel(dev, text="Основной выход (VB-Cable):").grid(row=0, column=0, padx=12, pady=(12, 4), sticky="w")
        self.out_menu = ctk.CTkOptionMenu(dev, variable=self.out_var, values=[DEFAULT_LABEL],
                                          command=self.on_device_change, dynamic_resizing=False)
        self.out_menu.grid(row=0, column=1, padx=12, pady=(12, 4), sticky="ew")

        ctk.CTkLabel(dev, text="Мой микрофон:").grid(row=1, column=0, padx=12, pady=4, sticky="w")
        self.mic_menu = ctk.CTkOptionMenu(dev, variable=self.mic_var, values=[NONE_LABEL],
                                          command=self.on_device_change, dynamic_resizing=False)
        self.mic_menu.grid(row=1, column=1, padx=12, pady=4, sticky="ew")

        ctk.CTkLabel(dev, text="Мои наушники:").grid(row=2, column=0, padx=12, pady=4, sticky="w")
        self.mon_menu = ctk.CTkOptionMenu(dev, variable=self.mon_var_dev, values=[DEFAULT_LABEL],
                                          command=self.on_device_change, dynamic_resizing=False)
        self.mon_menu.grid(row=2, column=1, padx=12, pady=4, sticky="ew")

        row3 = ctk.CTkFrame(dev, fg_color="transparent")
        row3.grid(row=3, column=0, columnspan=2, padx=12, pady=(4, 12), sticky="ew")
        ctk.CTkCheckBox(row3, text="Слышать звуки самому (в наушники)", variable=self.mon_var,
                        command=self.on_device_change).pack(side="left")
        ctk.CTkButton(row3, text="⟳ Обновить устройства", width=170, fg_color="#444", hover_color="#666",
                      command=self.refresh_devices).pack(side="right")

        # Управление
        ctl = ctk.CTkFrame(self, corner_radius=12)
        ctl.grid(row=1, column=0, padx=14, pady=6, sticky="ew")
        ctl.columnconfigure(1, weight=1)

        self.vol_label = ctk.CTkLabel(ctl, text="", width=210, anchor="w")
        self.vol_label.grid(row=0, column=0, padx=12, pady=(12, 4), sticky="w")
        self.vol_slider = ctk.CTkSlider(ctl, from_=0, to=100, number_of_steps=100, command=self.on_volume)
        self.vol_slider.grid(row=0, column=1, padx=12, pady=(12, 4), sticky="ew")
        self.vol_slider.set(self.cfg["volume"])

        self.mic_label = ctk.CTkLabel(ctl, text="", width=210, anchor="w")
        self.mic_label.grid(row=1, column=0, padx=12, pady=4, sticky="w")
        self.mic_slider = ctk.CTkSlider(ctl, from_=0, to=200, number_of_steps=200, command=self.on_mic_volume)
        self.mic_slider.grid(row=1, column=1, padx=12, pady=4, sticky="ew")
        self.mic_slider.set(self.cfg["mic_volume"])

        self.bass_label = ctk.CTkLabel(ctl, text="", width=210, anchor="w")
        self.bass_label.grid(row=2, column=0, padx=12, pady=4, sticky="w")
        self.bass_slider = ctk.CTkSlider(ctl, from_=0, to=500, number_of_steps=500,
                                         command=self.on_bass, button_color=COLOR_BASS,
                                         button_hover_color=COLOR_BASS_HOVER, progress_color=COLOR_BASS)
        self.bass_slider.grid(row=2, column=1, padx=12, pady=4, sticky="ew")
        self.bass_slider.set(self.cfg["bass"])

        self.bass_global_var = tk.BooleanVar(value=bool(self.cfg["bass_global"]))
        ctk.CTkCheckBox(ctl, text="Бас-буст на ВСЕ звуки сразу", variable=self.bass_global_var,
                        command=self.on_bass_global).grid(row=3, column=0, columnspan=2, padx=12, pady=4, sticky="w")

        stop_row = ctk.CTkFrame(ctl, fg_color="transparent")
        stop_row.grid(row=4, column=0, columnspan=2, padx=12, pady=(6, 12), sticky="ew")
        ctk.CTkButton(stop_row, text="■  СТОП", width=140, height=40, font=ctk.CTkFont(size=16, weight="bold"),
                      fg_color="#b3261e", hover_color="#d6342b", command=self.stop_all).pack(side="left")
        self.stop_hk_btn = ctk.CTkButton(stop_row, text="", width=260, height=40, fg_color="#444",
                                         hover_color="#666", command=self.record_stop_hotkey)
        self.stop_hk_btn.pack(side="left", padx=10)
        ctk.CTkButton(stop_row, text="✕", width=40, height=40, fg_color="#444", hover_color="#666",
                      command=self.clear_stop_hotkey).pack(side="left")

        self.update_labels()
        self.update_stop_hk_text()

        # Сетка кнопок
        grid = ctk.CTkFrame(self, corner_radius=12)
        grid.grid(row=2, column=0, padx=14, pady=6, sticky="nsew")
        for r in range(GRID):
            grid.rowconfigure(r, weight=1, uniform="r")
            grid.columnconfigure(r, weight=1, uniform="c")
        for i in range(SLOTS):
            btn = ctk.CTkButton(grid, text="", height=90, corner_radius=10,
                                font=ctk.CTkFont(size=13, weight="bold"),
                                command=lambda i=i: self.on_left_click(i))
            btn.grid(row=i // GRID, column=i % GRID, padx=5, pady=5, sticky="nsew")
            btn.bind("<Button-3>", lambda e, i=i: self.open_dialog(i))
            btn.bind("<Button-2>", lambda e, i=i: self.open_dialog(i))  # macOS
            self.buttons.append(btn)
            self.refresh_button(i)

        self.status = ctk.CTkLabel(self, text="", anchor="w", text_color="#aaaaaa")
        self.status.grid(row=3, column=0, padx=16, pady=(2, 10), sticky="ew")

    def update_labels(self):
        self.vol_label.configure(text=f"Общая громкость: {int(self.vol_slider.get())}%")
        self.mic_label.configure(text=f"Громкость микрофона: {int(self.mic_slider.get())}%")
        self.bass_label.configure(text=f"Bass Boost / Перегруз: {int(self.bass_slider.get())}%")

    def update_stop_hk_text(self):
        hk = self.cfg["stop_hotkey"]
        self.stop_hk_btn.configure(text=f"Бинд «Стоп»: {hk if hk else 'не задан (нажми)'}")

    # ---------- кнопки слотов ----------
    def slot_colors(self, i):
        s = self.cfg["slots"][i]
        if not s["path"]:
            return COLOR_EMPTY, COLOR_EMPTY_HOVER
        if s["bass"]:
            return COLOR_BASS, COLOR_BASS_HOVER
        return COLOR_FILLED, COLOR_FILLED_HOVER

    def refresh_button(self, i):
        s = self.cfg["slots"][i]
        if s["path"]:
            name = s["name"] or Path(s["path"]).stem
            text = name if len(name) <= 22 else name[:21] + "…"
            if s["hotkey"]:
                text += f"\n[{s['hotkey']}]"
            if s["bass"]:
                text += "\nBASS"
        else:
            text = "Пусто\n(ПКМ — настроить)"
        fg, hv = self.slot_colors(i)
        self.buttons[i].configure(text=text, fg_color=fg, hover_color=hv)

    def flash(self, i):
        def go():
            self.buttons[i].configure(fg_color=COLOR_FLASH)
            self.after(160, lambda: self.buttons[i].configure(fg_color=self.slot_colors(i)[0]))
        self.call_ui(go)

    def on_left_click(self, i):
        if not self.cfg["slots"][i]["path"]:
            self.open_dialog(i)
        else:
            self.play_slot(i)

    def open_dialog(self, i):
        SlotDialog(self, i)

    # ---------- воспроизведение ----------
    def play_slot(self, i):
        s = self.cfg["slots"][i]
        path = s["path"]
        if not path:
            return
        if not Path(path).exists():
            self.set_status(f"Слот {i + 1}: файл не найден — {path}")
            return

        def worker():
            try:
                self.engine.play(i, path, bool(s["bass"]))
                self.flash(i)
            except Exception as e:
                self.set_status(f"Слот {i + 1}: ошибка воспроизведения — {e}")

        if self.engine.is_cached(path):
            worker()
        else:
            self.set_status(f"Загружаю {Path(path).name}…")
            threading.Thread(target=worker, daemon=True).start()

    def stop_all(self):
        self.engine.stop_all()

    def preload_async(self):
        paths = [s["path"] for s in self.cfg["slots"] if s["path"] and Path(s["path"]).exists()]

        def worker():
            for p in paths:
                try:
                    self.engine.get_sound(p)
                except Exception as e:
                    self.set_status(f"Не удалось прочитать {Path(p).name}: {e}")
        threading.Thread(target=worker, daemon=True).start()

    # ---------- устройства ----------
    def scan_devices(self):
        self.out_map, self.in_map = {}, {}
        try:
            apis = sd.query_hostapis()
            for i, d in enumerate(sd.query_devices()):
                api = apis[d["hostapi"]]["name"].replace("Windows ", "")
                if "WDM-KS" in api:
                    continue
                label = f"{d['name']} [{api}]"
                if d["max_output_channels"] > 0:
                    lab = label if label not in self.out_map else f"{label} #{i}"
                    self.out_map[lab] = i
                if d["max_input_channels"] > 0:
                    lab = label if label not in self.in_map else f"{label} #{i}"
                    self.in_map[lab] = i
        except Exception as e:
            self.set_status(f"Ошибка получения списка устройств: {e}")

        out_labels = [DEFAULT_LABEL] + list(self.out_map.keys())
        in_labels = [NONE_LABEL, DEFAULT_LABEL] + list(self.in_map.keys())
        self.out_menu.configure(values=out_labels)
        self.mon_menu.configure(values=out_labels)
        self.mic_menu.configure(values=in_labels)

        # Если сохранённого устройства нет — подбираем разумное значение
        if self.out_var.get() not in out_labels:
            self.out_var.set(self.auto_cable(self.out_map) or DEFAULT_LABEL)
        elif self.out_var.get() == DEFAULT_LABEL and not Path(CONFIG_PATH).exists():
            self.out_var.set(self.auto_cable(self.out_map) or DEFAULT_LABEL)
        if self.mon_var_dev.get() not in out_labels:
            self.mon_var_dev.set(DEFAULT_LABEL)
        if self.mic_var.get() not in in_labels:
            self.mic_var.set(NONE_LABEL)

    @staticmethod
    def auto_cable(out_map):
        cands = [l for l in out_map if "cable input" in l.lower()]
        for l in cands:
            if "WASAPI" in l:
                return l
        return cands[0] if cands else None

    def refresh_devices(self):
        self.engine.close_streams()
        try:
            sd._terminate()
            sd._initialize()
        except Exception:
            pass
        self.scan_devices()
        self.apply_audio()

    def on_device_change(self, *_):
        self.save_config()
        self.apply_audio()

    def apply_audio(self):
        out_label = self.out_var.get()
        out_idx = None if out_label == DEFAULT_LABEL else self.out_map.get(out_label)

        mic_label = self.mic_var.get()
        if mic_label == NONE_LABEL:
            mic_sel = "off"
        elif mic_label == DEFAULT_LABEL:
            mic_sel = None
        else:
            mic_sel = self.in_map.get(mic_label, "off")

        mon_label = self.mon_var_dev.get()
        mon_idx = None if mon_label == DEFAULT_LABEL else self.out_map.get(mon_label)

        errors = self.engine.start(out_idx, mic_sel, mon_idx, bool(self.mon_var.get()))
        if errors:
            self.status.configure(text="⚠ " + " | ".join(errors))
        else:
            mic_txt = "микрофон в миксе" if self.engine.mic_enabled else "микрофон выключен"
            mon_txt = "наушники включены" if self.engine.monitor_enabled else "наушники выключены"
            self.status.configure(text=f"Аудио запущено ({self.engine.sr} Гц): {mic_txt}, {mon_txt}")
        self.preload_async()

    # ---------- ползунки ----------
    def on_volume(self, v):
        self.engine.volume = float(v) / 100.0
        self.cfg["volume"] = int(v)
        self.update_labels()
        self.schedule_save()

    def on_mic_volume(self, v):
        self.engine.mic_volume = float(v) / 100.0
        self.cfg["mic_volume"] = int(v)
        self.update_labels()
        self.schedule_save()

    def on_bass(self, v):
        self.engine.bass_amount = float(v) / 100.0
        self.cfg["bass"] = int(v)
        self.update_labels()
        self.schedule_save()

    def on_bass_global(self):
        self.engine.bass_global = bool(self.bass_global_var.get())
        self.cfg["bass_global"] = self.engine.bass_global
        self.save_config()

    # ---------- горячие клавиши ----------
    def _hk_fire(self, i):
        now = time.time()
        if now - self.last_fire.get(i, 0) < 0.15:  # защита от автоповтора клавиши
            return
        self.last_fire[i] = now
        self.play_slot(i)

    def _hk_stop(self):
        self.engine.stop_all()

    def register_hotkeys(self):
        if self.capturing:
            return
        try:
            keyboard.unhook_all_hotkeys()
        except Exception:
            pass
        errors = []
        for i, s in enumerate(self.cfg["slots"]):
            if s["hotkey"] and s["path"]:
                try:
                    keyboard.add_hotkey(s["hotkey"], self._hk_fire, args=(i,))
                except Exception as e:
                    errors.append(f"слот {i + 1} ({s['hotkey']}): {e}")
        if self.cfg["stop_hotkey"]:
            try:
                keyboard.add_hotkey(self.cfg["stop_hotkey"], self._hk_stop)
            except Exception as e:
                errors.append(f"стоп ({self.cfg['stop_hotkey']}): {e}")
        if errors:
            self.status.configure(text="⚠ Бинды не зарегистрированы: " + "; ".join(errors))

    def capture_hotkey(self, on_done):
        """Записывает сочетание клавиш в фоне и вызывает on_done(строка | None)."""
        if self.capturing:
            return
        self.capturing = True
        try:
            keyboard.unhook_all_hotkeys()  # чтобы существующие бинды не срабатывали во время записи
        except Exception:
            pass

        def worker():
            hk = None
            try:
                hk = keyboard.read_hotkey(suppress=False)
            except Exception:
                hk = None

            def finish():
                self.capturing = False
                self.register_hotkeys()
                on_done(None if hk in (None, "", "esc") else hk)
            self.call_ui(finish)

        threading.Thread(target=worker, daemon=True).start()

    def record_stop_hotkey(self):
        self.stop_hk_btn.configure(text="Нажми сочетание… (Esc — отмена)")

        def done(hk):
            if hk:
                self.cfg["stop_hotkey"] = hk
                self.save_config()
                self.register_hotkeys()
            self.update_stop_hk_text()

        self.capture_hotkey(done)

    def clear_stop_hotkey(self):
        self.cfg["stop_hotkey"] = ""
        self.save_config()
        self.register_hotkeys()
        self.update_stop_hk_text()

    # ---------- сохранение ----------
    def schedule_save(self):
        if self.save_job is not None:
            try:
                self.after_cancel(self.save_job)
            except Exception:
                pass
        self.save_job = self.after(400, self.save_config)

    def save_config(self):
        self.save_job = None
        self.cfg["out_device"] = self.out_var.get()
        self.cfg["mic_device"] = self.mic_var.get()
        self.cfg["mon_device"] = self.mon_var_dev.get()
        self.cfg["monitor"] = bool(self.mon_var.get())
        self.cfg["volume"] = int(self.vol_slider.get())
        self.cfg["mic_volume"] = int(self.mic_slider.get())
        self.cfg["bass"] = int(self.bass_slider.get())
        self.cfg["bass_global"] = bool(self.bass_global_var.get())
        try:
            tmp = CONFIG_PATH.with_suffix(".json.tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
            tmp.replace(CONFIG_PATH)
        except Exception as e:
            self.status.configure(text=f"⚠ Не удалось сохранить config.json: {e}")

    def on_close(self):
        self.save_config()
        try:
            keyboard.unhook_all_hotkeys()
        except Exception:
            pass
        self.engine.close_streams()
        self.destroy()


if __name__ == "__main__":
    ctk.set_appearance_mode("dark")
    ctk.set_default_color_theme("blue")
    try:
        App().mainloop()
    except Exception as exc:
        messagebox.showerror("Soundpad", f"Критическая ошибка: {exc}")
        raise
