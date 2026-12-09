import multiprocessing
import os
import sys

# --- Interceptacao imediata de subprocessos internos em builds PyInstaller ---
# Evita que chamadas como [sys.executable, "-c", ...] (multiprocessing.resource_tracker / loky)
# ou [sys.executable, "-m", ...] (cuda.pathfinder) abram janelas duplicadas do LacevApp.
if __name__ == "__main__":
    multiprocessing.freeze_support()
    if getattr(sys, "frozen", False):
        _idx = 1
        while (
            _idx < len(sys.argv)
            and sys.argv[_idx].startswith("-")
            and sys.argv[_idx] not in ("-c", "-m", "--", "--check-backend")
        ):
            _idx += 1
        if _idx + 1 < len(sys.argv) and sys.argv[_idx] == "-c":
            _code = sys.argv[_idx + 1]
            sys.argv = ["-c"] + sys.argv[_idx + 2:]
            exec(compile(_code, "<frozen-c>", "exec"), {"__name__": "__main__"})
            sys.exit(0)
        elif _idx + 1 < len(sys.argv) and sys.argv[_idx] == "-m":
            import runpy as _runpy
            _mod = sys.argv[_idx + 1]
            sys.argv = [_mod] + sys.argv[_idx + 2:]
            _runpy.run_module(_mod, run_name="__main__")
            sys.exit(0)

import tkinter as tk
from tkinter import ttk, filedialog, messagebox, scrolledtext
from ttkthemes import ThemedTk
from PIL import Image, ImageTk
try:
    import PIL._tkinter_finder
except ImportError:
    pass
import time
import threading
import queue
import platform
import shutil
import warnings
import traceback
from pathlib import Path
from sklearn.exceptions import UndefinedMetricWarning

# --- Suprimir avisos ---
warnings.filterwarnings('ignore', category=UserWarning, message='.*pkg_resources is deprecated.*')
warnings.filterwarnings('ignore', category=UndefinedMetricWarning)
warnings.filterwarnings('ignore', category=RuntimeWarning, module='nolds')

# Importar logica
import cuda_backend
import processing_logic
import plotting_logic
import report_logic


def resource_path(relative_path):
    """Retorna o caminho absoluto do recurso, compativel com PyInstaller e desenvolvimento."""
    if hasattr(sys, '_MEIPASS'):
        return Path(sys._MEIPASS) / relative_path
    return Path(__file__).parent / relative_path


# --- Paleta Moderna LACEV (Dark Slate & Emerald) ---
PALETTE = {
    "bg": "#0f172a",
    "surface": "#1e293b",
    "surface_alt": "#162032",
    "border": "#334155",
    "input_bg": "#0b1220",
    "fg": "#f8fafc",
    "fg_muted": "#94a3b8",
    "accent": "#10b981",
    "accent_hover": "#059669",
    "accent_fg": "#052e16",
    "secondary": "#0284c7",
    "secondary_hover": "#0369a1",
    "neutral_btn": "#334155",
    "neutral_hover": "#475569",
    "danger": "#dc2626",
    "danger_hover": "#b91c1c",
    "disabled_bg": "#1e293b",
    "disabled_fg": "#64748b",
    "badge_cuda_bg": "#064e3b",
    "badge_cuda_fg": "#6ee7b7",
    "badge_cpu_bg": "#1e3a5f",
    "badge_cpu_fg": "#7dd3fc",
    "log_bg": "#090f1d",
    "log_fg": "#e2e8f0",
}


class ExperimentDescriptionDialog(tk.Toplevel):
    def __init__(self, parent):
        super().__init__(parent)
        self.transient(parent)
        self.title("Descricao do Experimento")
        self.geometry("520x320")
        self.configure(bg=PALETTE["bg"])
        self.protocol("WM_DELETE_WINDOW", self._on_cancel)
        self.description = None

        main_frame = ttk.Frame(self, padding="14", style="App.TFrame")
        main_frame.pack(fill=tk.BOTH, expand=True)

        ttk.Label(
            main_frame,
            text="Descreva o experimento (objetivos, metodos, significado das classes, etc.):",
            style="App.TLabel",
            wraplength=480,
        ).pack(pady=(0, 8), anchor="w")

        self.text_widget = scrolledtext.ScrolledText(
            main_frame, wrap=tk.WORD, height=10,
            bg=PALETTE["input_bg"], fg=PALETTE["fg"],
            insertbackground=PALETTE["accent"], relief="flat",
            highlightthickness=1, highlightbackground=PALETTE["border"],
            highlightcolor=PALETTE["accent"], font=("DejaVu Sans", 10),
        )
        self.text_widget.pack(fill=tk.BOTH, expand=True, pady=4)
        self.text_widget.focus_set()

        button_frame = ttk.Frame(main_frame, style="App.TFrame")
        button_frame.pack(fill=tk.X, pady=(10, 0))

        ttk.Button(button_frame, text="Gerar Relatorio", command=self._on_ok, style="Primary.TButton").pack(side=tk.RIGHT, padx=(8, 0))
        ttk.Button(button_frame, text="Cancelar", command=self._on_cancel, style="Neutral.TButton").pack(side=tk.RIGHT)

        self.grab_set()

    def _on_ok(self, event=None):
        self.description = self.text_widget.get("1.0", tk.END).strip()
        if not self.description:
            messagebox.showwarning(
                "Aviso",
                "A descricao esta vazia. Por favor, forneca alguns detalhes sobre o experimento.",
                parent=self
            )
            return
        self.destroy()

    def _on_cancel(self):
        self.description = None
        self.destroy()


class LacevApp(ThemedTk):
    def __init__(self):
        super().__init__(className="LacevApp")
        try:
            self.set_theme("clam")
        except tk.TclError:
            pass

        self.title("LacevApp - Plant Electrophysiology Processor")
        self.geometry("1060x760")
        self.minsize(820, 620)
        self.configure(bg=PALETTE["bg"])

        # Estado de hardware (CUDA / CPU)
        self.hw_info = cuda_backend.get_backend_info()
        self.use_cuda_var = tk.BooleanVar(value=self.hw_info["cuda_available"])

        # Variaveis de estado originais
        self.base_path = tk.StringVar()
        self.total_time_minutes = tk.StringVar(value="1440")
        self.window_minutes = tk.StringVar(value="1")
        self.powerline_loc = tk.StringVar(value="America (60Hz)")
        self.topology_var = tk.StringVar(value="Single-Channel")
        self.baseline_minutes = tk.StringVar(value="10")

        self.theme_dark_var = tk.BooleanVar(value=True)
        self.theme_light_var = tk.BooleanVar(value=True)
        self.pub_export_var = tk.BooleanVar(value=False)
        self.auto_fs_var = tk.BooleanVar(value=True)

        self.feature_groups = [
            'ApEn', 'DFA', 'Lyapunov', 'Raw_Stats',
            'FFT_Stats', 'PSD_Stats', 'Bandpower', 'Delta_dB',
            'Aperiodic', 'Attractor_MSE', 'Z_Scores'
        ]
        self.feature_vars = {group: tk.BooleanVar(value=True) for group in self.feature_groups}

        self.status_var = tk.StringVar(value="Pronto para iniciar.")
        self.progress_pct_var = tk.StringVar(value="0%")

        self.stop_event = threading.Event()
        self.is_running = False
        self._layout_mode = None
        self._resize_job = None

        # Filas thread-safe para manter a GUI 100% responsiva
        self.log_queue = queue.Queue()
        self.ui_queue = queue.Queue()

        self._configure_styles()
        self._load_window_icon()
        self._create_widgets()
        self._update_hw_badge()

        self._log(self._format_startup_banner())
        self.after(40, self._process_queues)

    def _load_window_icon(self):
        try:
            ico_path = resource_path("assets/lacev-App.ico")
            png_path = resource_path("assets/lacev-App.png")
            if ico_path.exists() and platform.system() == 'Windows':
                self.iconbitmap(ico_path)
            elif png_path.exists():
                self._icon_img = tk.PhotoImage(file=str(png_path))
                self.iconphoto(True, self._icon_img)
        except Exception:
            pass

    def _format_startup_banner(self):
        if self.hw_info["cuda_available"]:
            return (
                f"LacevApp inicializado | Protocolo Espectral LACEV v1.0 (P0-P5) | "
                f"GPU CUDA detectada: {self.hw_info['device_name']} ({self.hw_info['vram_mb']} MB VRAM) "
                f"+ {self.hw_info['cpu_count']} threads CPU."
            )
        return (
            f"LacevApp inicializado | Protocolo Espectral LACEV v1.0 (P0-P5) | "
            f"Modo CPU Multi-Core ({self.hw_info['cpu_count']} threads, Numba JIT)."
        )

    def _configure_styles(self):
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        base_font = ("DejaVu Sans", 9)
        bold_font = ("DejaVu Sans", 9, "bold")
        title_font = ("DejaVu Sans", 15, "bold")
        sub_font = ("DejaVu Sans", 9)
        card_title_font = ("DejaVu Sans", 10, "bold")

        style.configure(".", background=PALETTE["bg"], foreground=PALETTE["fg"], font=base_font)
        style.configure("App.TFrame", background=PALETTE["bg"])
        style.configure("Header.TFrame", background=PALETTE["surface"])
        style.configure("Card.TFrame", background=PALETTE["surface"])
        style.configure("CardInner.TFrame", background=PALETTE["surface"])
        style.configure("SubCard.TFrame", background=PALETTE["surface_alt"])

        style.configure("App.TLabel", background=PALETTE["bg"], foreground=PALETTE["fg"], font=base_font)
        style.configure("HeaderTitle.TLabel", background=PALETTE["surface"], foreground=PALETTE["fg"], font=title_font)
        style.configure("HeaderSub.TLabel", background=PALETTE["surface"], foreground=PALETTE["fg_muted"], font=sub_font)
        style.configure("CardTitle.TLabel", background=PALETTE["surface"], foreground=PALETTE["accent"], font=card_title_font)
        style.configure("Card.TLabel", background=PALETTE["surface"], foreground=PALETTE["fg"], font=base_font)
        style.configure("CardMuted.TLabel", background=PALETTE["surface"], foreground=PALETTE["fg_muted"], font=("DejaVu Sans", 8))
        style.configure("SubCard.TLabel", background=PALETTE["surface_alt"], foreground=PALETTE["fg_muted"], font=("DejaVu Sans", 8, "bold"))
        style.configure("Status.TLabel", background=PALETTE["surface"], foreground=PALETTE["fg_muted"], font=("DejaVu Sans", 9))
        style.configure("Pct.TLabel", background=PALETTE["surface"], foreground=PALETTE["accent"], font=("DejaVu Sans", 9, "bold"))

        # Entradas e Comboboxes
        style.configure(
            "Modern.TEntry",
            fieldbackground=PALETTE["input_bg"],
            foreground=PALETTE["fg"],
            insertcolor=PALETTE["accent"],
            bordercolor=PALETTE["border"],
            lightcolor=PALETTE["border"],
            darkcolor=PALETTE["border"],
            padding=(8, 5),
        )
        style.map(
            "Modern.TEntry",
            fieldbackground=[("readonly", PALETTE["surface_alt"]), ("disabled", PALETTE["surface_alt"])],
            foreground=[("readonly", PALETTE["fg_muted"]), ("disabled", PALETTE["disabled_fg"])],
            bordercolor=[("focus", PALETTE["accent"])],
        )

        style.configure(
            "Modern.TCombobox",
            fieldbackground=PALETTE["input_bg"],
            background=PALETTE["neutral_btn"],
            foreground=PALETTE["fg"],
            arrowcolor=PALETTE["fg"],
            bordercolor=PALETTE["border"],
            lightcolor=PALETTE["border"],
            darkcolor=PALETTE["border"],
            padding=(6, 4),
        )
        style.map(
            "Modern.TCombobox",
            fieldbackground=[("readonly", PALETTE["input_bg"]), ("disabled", PALETTE["surface_alt"])],
            foreground=[("readonly", PALETTE["fg"]), ("disabled", PALETTE["disabled_fg"])],
            selectbackground=[("readonly", PALETTE["input_bg"])],
            selectforeground=[("readonly", PALETTE["fg"])],
            bordercolor=[("focus", PALETTE["accent"])],
        )
        # Estilo do dropdown listbox de Combobox
        self.option_add("*TCombobox*Listbox.background", PALETTE["surface"])
        self.option_add("*TCombobox*Listbox.foreground", PALETTE["fg"])
        self.option_add("*TCombobox*Listbox.selectBackground", PALETTE["accent"])
        self.option_add("*TCombobox*Listbox.selectForeground", PALETTE["accent_fg"])

        # Checkbuttons
        style.configure(
            "Card.TCheckbutton",
            background=PALETTE["surface"],
            foreground=PALETTE["fg"],
            indicatorcolor=PALETTE["input_bg"],
            indicatorrelief="flat",
            padding=(4, 3),
        )
        style.map(
            "Card.TCheckbutton",
            background=[("active", PALETTE["surface"])],
            indicatorcolor=[("selected", PALETTE["accent"]), ("active", PALETTE["border"])],
            foreground=[("disabled", PALETTE["disabled_fg"])],
        )

        style.configure(
            "SubCard.TCheckbutton",
            background=PALETTE["surface_alt"],
            foreground=PALETTE["fg"],
            indicatorcolor=PALETTE["input_bg"],
            indicatorrelief="flat",
            padding=(4, 3),
        )
        style.map(
            "SubCard.TCheckbutton",
            background=[("active", PALETTE["surface_alt"])],
            indicatorcolor=[("selected", PALETTE["accent"]), ("active", PALETTE["border"])],
            foreground=[("disabled", PALETTE["disabled_fg"])],
        )

        # Botoes
        style.configure(
            "Primary.TButton",
            background=PALETTE["accent"],
            foreground=PALETTE["accent_fg"],
            font=bold_font,
            borderwidth=0,
            focusthickness=0,
            padding=(12, 8),
        )
        style.map(
            "Primary.TButton",
            background=[("disabled", PALETTE["disabled_bg"]), ("active", PALETTE["accent_hover"]), ("pressed", PALETTE["accent_hover"])],
            foreground=[("disabled", PALETTE["disabled_fg"])],
        )

        style.configure(
            "Secondary.TButton",
            background=PALETTE["secondary"],
            foreground=PALETTE["fg"],
            font=bold_font,
            borderwidth=0,
            focusthickness=0,
            padding=(12, 8),
        )
        style.map(
            "Secondary.TButton",
            background=[("disabled", PALETTE["disabled_bg"]), ("active", PALETTE["secondary_hover"]), ("pressed", PALETTE["secondary_hover"])],
            foreground=[("disabled", PALETTE["disabled_fg"])],
        )

        style.configure(
            "Neutral.TButton",
            background=PALETTE["neutral_btn"],
            foreground=PALETTE["fg"],
            font=bold_font,
            borderwidth=0,
            focusthickness=0,
            padding=(10, 6),
        )
        style.map(
            "Neutral.TButton",
            background=[("disabled", PALETTE["disabled_bg"]), ("active", PALETTE["neutral_hover"]), ("pressed", PALETTE["neutral_hover"])],
            foreground=[("disabled", PALETTE["disabled_fg"])],
        )

        style.configure(
            "Small.TButton",
            background=PALETTE["neutral_btn"],
            foreground=PALETTE["fg_muted"],
            font=("DejaVu Sans", 8),
            borderwidth=0,
            padding=(8, 3),
        )
        style.map(
            "Small.TButton",
            background=[("active", PALETTE["neutral_hover"])],
            foreground=[("active", PALETTE["fg"])],
        )

        style.configure(
            "Danger.TButton",
            background=PALETTE["danger"],
            foreground=PALETTE["fg"],
            font=bold_font,
            borderwidth=0,
            focusthickness=0,
            padding=(12, 8),
        )
        style.map(
            "Danger.TButton",
            background=[("disabled", PALETTE["disabled_bg"]), ("active", PALETTE["danger_hover"]), ("pressed", PALETTE["danger_hover"])],
            foreground=[("disabled", PALETTE["disabled_fg"])],
        )

        # Progressbar e Scrollbar
        style.configure(
            "Modern.Horizontal.TProgressbar",
            troughcolor=PALETTE["input_bg"],
            background=PALETTE["accent"],
            bordercolor=PALETTE["border"],
            lightcolor=PALETTE["accent"],
            darkcolor=PALETTE["accent"],
            thickness=10,
        )
        style.configure(
            "Modern.Vertical.TScrollbar",
            background=PALETTE["neutral_btn"],
            troughcolor=PALETTE["bg"],
            bordercolor=PALETTE["bg"],
            arrowcolor=PALETTE["fg_muted"],
            relief="flat",
        )
        style.map(
            "Modern.Vertical.TScrollbar",
            background=[("active", PALETTE["neutral_hover"])],
        )

    def _make_card(self, parent, title, subtitle=None):
        outer = tk.Frame(parent, bg=PALETTE["surface"], highlightbackground=PALETTE["border"], highlightthickness=1)
        inner = ttk.Frame(outer, padding=(14, 12), style="Card.TFrame")
        inner.pack(fill=tk.BOTH, expand=True)

        header_row = ttk.Frame(inner, style="Card.TFrame")
        header_row.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(header_row, text=title, style="CardTitle.TLabel").pack(side=tk.LEFT)
        if subtitle:
            ttk.Label(header_row, text=subtitle, style="CardMuted.TLabel").pack(side=tk.RIGHT)

        body = ttk.Frame(inner, style="Card.TFrame")
        body.pack(fill=tk.BOTH, expand=True)
        return outer, body

    def _create_widgets(self):
        # Container raiz
        root_container = ttk.Frame(self, style="App.TFrame")
        root_container.pack(fill=tk.BOTH, expand=True)

        # --- Header Fixo ---
        header_outer = tk.Frame(root_container, bg=PALETTE["surface"], highlightbackground=PALETTE["border"], highlightthickness=1)
        header_outer.pack(fill=tk.X, padx=14, pady=(12, 8))

        header_bar = ttk.Frame(header_outer, padding=(14, 10), style="Header.TFrame")
        header_bar.pack(fill=tk.X)

        left_header = ttk.Frame(header_bar, style="Header.TFrame")
        left_header.pack(side=tk.LEFT, fill=tk.Y)

        try:
            logo_path = resource_path("assets/lacev-App.png")
            logo_img = Image.open(logo_path)
            orig_w, orig_h = logo_img.size
            target_h = 54
            target_w = max(1, int(orig_w * (target_h / orig_h)))
            resized = logo_img.resize((target_w, target_h), Image.Resampling.LANCZOS)
            self.logo_photo = ImageTk.PhotoImage(resized)
            ttk.Label(left_header, image=self.logo_photo, style="HeaderTitle.TLabel").pack(side=tk.LEFT, padx=(0, 14))
        except Exception:
            pass

        title_stack = ttk.Frame(left_header, style="Header.TFrame")
        title_stack.pack(side=tk.LEFT, fill=tk.Y)
        ttk.Label(title_stack, text="LacevApp", style="HeaderTitle.TLabel").pack(anchor="w")
        ttk.Label(
            title_stack,
            text="Plant Electrophysiology Processor | Spectral Protocol LACEV v1.0 (P0-P5)",
            style="HeaderSub.TLabel",
        ).pack(anchor="w", pady=(2, 0))

        right_header = ttk.Frame(header_bar, style="Header.TFrame")
        right_header.pack(side=tk.RIGHT, fill=tk.Y)

        self.hw_badge = tk.Label(
            right_header,
            text="",
            font=("DejaVu Sans", 8, "bold"),
            padx=10,
            pady=5,
            relief="flat",
        )
        self.hw_badge.pack(anchor="e")

        self.chk_cuda = ttk.Checkbutton(
            right_header,
            text="Usar GPU CUDA (quando disponivel)",
            variable=self.use_cuda_var,
            command=self._on_cuda_toggle,
            style="Card.TCheckbutton",
        )
        self.chk_cuda.pack(anchor="e", pady=(4, 0))
        if not self.hw_info["cuda_available"]:
            self.chk_cuda.config(state=tk.DISABLED)

        # --- Area Principal Responsiva com Scroll Inteligente ---
        scroll_host = ttk.Frame(root_container, style="App.TFrame")
        scroll_host.pack(fill=tk.BOTH, expand=True, padx=14, pady=(0, 12))

        self.canvas = tk.Canvas(scroll_host, bg=PALETTE["bg"], highlightthickness=0, bd=0)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        self.v_scrollbar = ttk.Scrollbar(
            scroll_host, orient="vertical", command=self.canvas.yview, style="Modern.Vertical.TScrollbar"
        )
        self.v_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.canvas.configure(yscrollcommand=self.v_scrollbar.set)

        self.main_frame = ttk.Frame(self.canvas, style="App.TFrame")
        self.canvas_window = self.canvas.create_window((0, 0), window=self.main_frame, anchor="nw")

        # --- Bloco Superior Adaptativo (Settings + Plotting lado a lado em telas largas) ---
        self.top_grid = ttk.Frame(self.main_frame, style="App.TFrame")
        self.top_grid.pack(fill=tk.X, expand=False, pady=(0, 10))

        # 1. Settings Card
        self.settings_card, settings_body = self._make_card(
            self.top_grid, "1. Settings", "Parametros de sinal e normalizacao"
        )
        settings_body.columnconfigure(1, weight=1)
        settings_body.columnconfigure(3, weight=1)

        # Linha da pasta base
        folder_row = ttk.Frame(settings_body, style="Card.TFrame")
        folder_row.grid(row=0, column=0, columnspan=4, sticky="ew", pady=(0, 10))
        folder_row.columnconfigure(1, weight=1)

        self.btn_open_folder = ttk.Button(
            folder_row, text="Open Folder", command=self._select_folder, style="Neutral.TButton"
        )
        self.btn_open_folder.grid(row=0, column=0, padx=(0, 8), sticky="w")
        ttk.Entry(
            folder_row, textvariable=self.base_path, state="readonly", style="Modern.TEntry"
        ).grid(row=0, column=1, sticky="ew")

        # Campos numericos e combos
        ttk.Label(settings_body, text="Tempo Total (min):", style="Card.TLabel").grid(row=1, column=0, sticky="w", pady=4, padx=(0, 6))
        ttk.Entry(settings_body, textvariable=self.total_time_minutes, width=10, style="Modern.TEntry").grid(row=1, column=1, sticky="ew", pady=4, padx=(0, 12))

        ttk.Label(settings_body, text="Janela (min):", style="Card.TLabel").grid(row=1, column=2, sticky="w", pady=4, padx=(0, 6))
        ttk.Entry(settings_body, textvariable=self.window_minutes, width=10, style="Modern.TEntry").grid(row=1, column=3, sticky="ew", pady=4)

        ttk.Label(settings_body, text="Baseline Z-Score (min):", style="Card.TLabel").grid(row=2, column=0, sticky="w", pady=4, padx=(0, 6))
        ttk.Entry(settings_body, textvariable=self.baseline_minutes, width=10, style="Modern.TEntry").grid(row=2, column=1, sticky="ew", pady=4, padx=(0, 12))

        ttk.Label(settings_body, text="Filtro Notch:", style="Card.TLabel").grid(row=2, column=2, sticky="w", pady=4, padx=(0, 6))
        ttk.Combobox(
            settings_body, textvariable=self.powerline_loc,
            values=["America (60Hz)", "Europe (50Hz)"], state="readonly", width=15, style="Modern.TCombobox"
        ).grid(row=2, column=3, sticky="ew", pady=4)

        ttk.Label(settings_body, text="Topologia:", style="Card.TLabel").grid(row=3, column=0, sticky="w", pady=4, padx=(0, 6))
        ttk.Combobox(
            settings_body, textvariable=self.topology_var,
            values=["Single-Channel", "Multi-Channel"], state="readonly", width=15, style="Modern.TCombobox"
        ).grid(row=3, column=1, sticky="ew", pady=4, padx=(0, 12))

        ttk.Checkbutton(
            settings_body,
            text="Auto-detectar fs (timestamps / metadata)",
            variable=self.auto_fs_var,
            style="Card.TCheckbutton",
        ).grid(row=3, column=2, columnspan=2, sticky="w", pady=4)

        ttk.Label(
            settings_body,
            text="Protocolo LACEV v1.0: P0-P5, Delta-dB, Aperiodico (1/f + joelho), MSE e Contracao Atratora",
            style="CardMuted.TLabel",
            wraplength=460,
        ).grid(row=4, column=0, columnspan=4, sticky="w", pady=(8, 0))

        # 3. Plotting Card
        self.plotting_card, plotting_body = self._make_card(
            self.top_grid, "3. Plotting", "Graficos longitudinais"
        )

        # Sub-bloco Temas
        theme_box = ttk.Frame(plotting_body, padding=(10, 6), style="SubCard.TFrame")
        theme_box.pack(fill=tk.X, pady=(0, 8))
        ttk.Label(theme_box, text="Temas:", style="SubCard.TLabel").pack(side=tk.LEFT, padx=(0, 8))
        ttk.Checkbutton(theme_box, text="Escuro", variable=self.theme_dark_var, style="SubCard.TCheckbutton").pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(theme_box, text="Claro", variable=self.theme_light_var, style="SubCard.TCheckbutton").pack(side=tk.LEFT, padx=5)
        ttk.Checkbutton(theme_box, text="Publicacao (400 DPI + SVG)", variable=self.pub_export_var, style="SubCard.TCheckbutton").pack(side=tk.RIGHT, padx=4)

        # Sub-bloco Caracteristicas
        feat_box = ttk.Frame(plotting_body, padding=(10, 8), style="SubCard.TFrame")
        feat_box.pack(fill=tk.X, pady=(0, 8))

        feat_header = ttk.Frame(feat_box, style="SubCard.TFrame")
        feat_header.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(feat_header, text="Caracteristicas a Plotar (Bandpower = P0-P5):", style="SubCard.TLabel").pack(side=tk.LEFT)
        ttk.Button(feat_header, text="Nenhuma", command=lambda: self._toggle_all_features(False), style="Small.TButton").pack(side=tk.RIGHT, padx=(4, 0))
        ttk.Button(feat_header, text="Todas", command=lambda: self._toggle_all_features(True), style="Small.TButton").pack(side=tk.RIGHT)

        feat_grid = ttk.Frame(feat_box, style="SubCard.TFrame")
        feat_grid.pack(fill=tk.X)
        for col_i in range(4):
            feat_grid.columnconfigure(col_i, weight=1)
        for i, (group, var) in enumerate(self.feature_vars.items()):
            ttk.Checkbutton(feat_grid, text=group, variable=var, style="SubCard.TCheckbutton").grid(
                row=i // 4, column=i % 4, padx=4, pady=2, sticky="w"
            )

        self.btn_generate_graphs = ttk.Button(
            plotting_body, text="Generate Selected Graphs", command=self._start_plotting, style="Secondary.TButton"
        )
        self.btn_generate_graphs.pack(fill=tk.X, pady=(2, 0))

        # --- 2. Actions Card (Barra de execucao principal) ---
        actions_card, actions_body = self._make_card(
            self.main_frame, "2. Actions", "Pipeline de extracao e relatorio estatistico"
        )
        actions_card.pack(fill=tk.X, pady=(0, 10))

        btn_row = ttk.Frame(actions_body, style="Card.TFrame")
        btn_row.pack(fill=tk.X)
        btn_row.columnconfigure(0, weight=2)
        btn_row.columnconfigure(1, weight=2)
        btn_row.columnconfigure(2, weight=1)

        self.btn_generate_csv = ttk.Button(
            btn_row, text="Generate TDAF-CSV", command=self._start_processing, style="Primary.TButton"
        )
        self.btn_generate_csv.grid(row=0, column=0, sticky="ew", padx=(0, 8))

        self.btn_generate_report = ttk.Button(
            btn_row, text="Generate Report (Statsmodels)", command=self._start_report_generation, style="Secondary.TButton"
        )
        self.btn_generate_report.grid(row=0, column=1, sticky="ew", padx=(0, 8))

        self.btn_stop = ttk.Button(
            btn_row, text="Stop Process", command=self._stop_action, state=tk.DISABLED, style="Danger.TButton"
        )
        self.btn_stop.grid(row=0, column=2, sticky="ew")

        # --- 4. Log & Progress Card ---
        feedback_card, feedback_body = self._make_card(
            self.main_frame, "4. Log & Progress", "Acompanhamento em tempo real"
        )
        feedback_card.pack(fill=tk.BOTH, expand=True)

        status_row = ttk.Frame(feedback_body, style="Card.TFrame")
        status_row.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(status_row, textvariable=self.status_var, style="Status.TLabel").pack(side=tk.LEFT)
        ttk.Label(status_row, textvariable=self.progress_pct_var, style="Pct.TLabel").pack(side=tk.RIGHT)

        self.progress_bar = ttk.Progressbar(
            feedback_body, orient="horizontal", mode="determinate", style="Modern.Horizontal.TProgressbar"
        )
        self.progress_bar.pack(fill=tk.X, pady=(0, 8))

        log_toolbar = ttk.Frame(feedback_body, style="Card.TFrame")
        log_toolbar.pack(fill=tk.X, pady=(0, 4))
        ttk.Label(log_toolbar, text="Console de Execucao", style="CardMuted.TLabel").pack(side=tk.LEFT)
        ttk.Button(log_toolbar, text="Limpar Console", command=self._clear_log_only, style="Small.TButton").pack(side=tk.RIGHT)

        log_frame = ttk.Frame(feedback_body, style="Card.TFrame")
        log_frame.pack(fill=tk.BOTH, expand=True)

        self.log_text = tk.Text(
            log_frame,
            state="disabled",
            wrap="word",
            height=11,
            bg=PALETTE["log_bg"],
            fg=PALETTE["log_fg"],
            insertbackground=PALETTE["accent"],
            relief="flat",
            highlightthickness=1,
            highlightbackground=PALETTE["border"],
            font=("DejaVu Sans Mono", 9),
            padx=8,
            pady=6,
        )
        log_scrollbar = ttk.Scrollbar(
            log_frame, orient="vertical", command=self.log_text.yview, style="Modern.Vertical.TScrollbar"
        )
        self.log_text.config(yscrollcommand=log_scrollbar.set)
        log_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        # Eventos responsivos com debounce
        self.canvas.bind("<Configure>", self._on_canvas_configure)
        self.main_frame.bind("<Configure>", self._on_frame_configure)
        self.bind_all("<Button-4>", self._on_mousewheel)
        self.bind_all("<Button-5>", self._on_mousewheel)
        self.bind_all("<MouseWheel>", self._on_mousewheel)

        self._apply_responsive_layout(1020)

    def _apply_responsive_layout(self, avail_width):
        target_mode = "wide" if avail_width >= 900 else "narrow"
        if target_mode == self._layout_mode:
            return
        self._layout_mode = target_mode

        self.settings_card.grid_forget()
        self.plotting_card.grid_forget()

        if target_mode == "wide":
            self.top_grid.columnconfigure(0, weight=1, uniform="topcards")
            self.top_grid.columnconfigure(1, weight=1, uniform="topcards")
            self.settings_card.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
            self.plotting_card.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        else:
            self.top_grid.columnconfigure(0, weight=1, uniform="")
            self.top_grid.columnconfigure(1, weight=0, uniform="")
            self.settings_card.grid(row=0, column=0, sticky="ew", pady=(0, 10))
            self.plotting_card.grid(row=1, column=0, sticky="ew")

    def _on_canvas_configure(self, event):
        self.canvas.itemconfig(self.canvas_window, width=event.width)
        # Mantem altura minima para o log expandir com a janela
        req_h = self.main_frame.winfo_reqheight()
        if event.height > req_h:
            self.canvas.itemconfig(self.canvas_window, height=event.height)
        else:
            self.canvas.itemconfig(self.canvas_window, height=req_h)

        if self._resize_job is not None:
            self.after_cancel(self._resize_job)
        self._resize_job = self.after(60, lambda w=event.width: self._apply_responsive_layout(w))

    def _on_frame_configure(self, event=None):
        self.canvas.configure(scrollregion=self.canvas.bbox("all"))

    def _on_mousewheel(self, event):
        # Se o ponteiro estiver sobre o log_text, rola apenas o log
        widget = self.winfo_containing(event.x_root, event.y_root)
        if widget is self.log_text:
            return
        # So rola o canvas se o conteudo for maior que a area visivel
        bbox = self.canvas.bbox("all")
        if not bbox or (bbox[3] - bbox[1]) <= self.canvas.winfo_height():
            return
        if event.num == 4:
            self.canvas.yview_scroll(-1, "units")
        elif event.num == 5:
            self.canvas.yview_scroll(1, "units")
        elif event.delta:
            self.canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    def _toggle_all_features(self, state):
        for var in self.feature_vars.values():
            var.set(state)

    def _on_cuda_toggle(self):
        enabled = bool(self.use_cuda_var.get())
        cuda_backend.set_cuda_enabled(enabled)
        self._update_hw_badge()
        mode_str = "CUDA GPU" if (enabled and self.hw_info["cuda_available"]) else "CPU Multi-Core"
        self._log(f"Modo de aceleracao alterado para: {mode_str}")

    def _update_hw_badge(self):
        use_gpu = bool(self.use_cuda_var.get()) and self.hw_info["cuda_available"]
        if use_gpu:
            self.hw_badge.config(
                text=f"CUDA ATIVO: {self.hw_info['device_name']} ({self.hw_info['vram_mb']} MB)",
                bg=PALETTE["badge_cuda_bg"],
                fg=PALETTE["badge_cuda_fg"],
            )
        else:
            self.hw_badge.config(
                text=f"CPU MULTI-CORE: {self.hw_info['cpu_count']} threads (Numba JIT)",
                bg=PALETTE["badge_cpu_bg"],
                fg=PALETTE["badge_cpu_fg"],
            )

    def _select_folder(self):
        path = filedialog.askdirectory()
        if path:
            raw_path = os.path.join(path, "raw")
            if not os.path.isdir(raw_path):
                messagebox.showerror("Erro", "A pasta selecionada deve conter uma subpasta 'raw'.")
                return
            self.base_path.set(path)
            self._log(f"Pasta base selecionada: {path}")

    # --- Comunicacao 100% Thread-Safe entre Workers e GUI ---

    def _log(self, message):
        self.log_queue.put(str(message))

    def _update_progress(self, value):
        self.ui_queue.put(("progress", float(value)))

    def _update_status(self, text):
        self.ui_queue.put(("status", str(text)))

    def _post_ui_action(self, action, payload=None):
        self.ui_queue.put((action, payload))

    def _process_queues(self):
        # 1. Drenar logs em lote (uma unica mutacao de Text por ciclo)
        log_batch = []
        for _ in range(200):
            try:
                log_batch.append(self.log_queue.get_nowait())
            except queue.Empty:
                break

        if log_batch:
            self.log_text.config(state="normal")
            self.log_text.insert(tk.END, "\n".join(log_batch) + "\n")
            self.log_text.see(tk.END)
            self.log_text.config(state="disabled")

        # 2. Drenar acoes de UI coalescendo progress/status
        latest_progress = None
        latest_status = None
        pending_actions = []

        while True:
            try:
                kind, payload = self.ui_queue.get_nowait()
            except queue.Empty:
                break
            if kind == "progress":
                latest_progress = payload
            elif kind == "status":
                latest_status = payload
            else:
                pending_actions.append((kind, payload))

        if latest_progress is not None:
            clamped = max(0.0, min(100.0, latest_progress))
            self.progress_bar['value'] = clamped
            self.progress_pct_var.set(f"{clamped:.1f}%" if 0.0 < clamped < 100.0 else f"{int(round(clamped))}%")

        if latest_status is not None:
            self.status_var.set(latest_status)

        for kind, payload in pending_actions:
            if kind == "ui_state":
                self._apply_ui_state(payload)
            elif kind == "clear_env":
                self._clear_environment()

        self.after(40, self._process_queues)

    def _clear_log_only(self):
        self.log_text.config(state='normal')
        self.log_text.delete('1.0', tk.END)
        self.log_text.config(state='disabled')

    def _clear_environment(self):
        self._clear_log_only()

        with self.log_queue.mutex:
            self.log_queue.queue.clear()

        self.progress_bar['value'] = 0
        self.progress_pct_var.set("0%")
        self.status_var.set("Ambiente limpo. Pronto para nova analise.")

        if self.base_path.get():
            base = Path(self.base_path.get())
            for folder in ["filtered", "features", "graphics"]:
                dir_path = base / folder
                if dir_path.exists():
                    try:
                        shutil.rmtree(dir_path)
                    except Exception as e:
                        print(f"Erro ao limpar {folder}: {e}")

        self._log("Ambiente e arquivos residuais limpos. Pronto para nova analise.")

    def _stop_action(self):
        self._log("Aviso: Solicitacao de interrupcao recebida. Parando processo e limpando ambiente...")
        self._update_status("Interrompendo processo...")
        self.stop_event.set()
        self.btn_stop.config(state=tk.DISABLED)

    def _validate_inputs(self):
        if not self.base_path.get():
            messagebox.showerror("Erro de Input", "Por favor, selecione uma pasta base.")
            return False
        try:
            float(self.total_time_minutes.get())
            float(self.window_minutes.get())
            float(self.baseline_minutes.get())
        except ValueError:
            messagebox.showerror("Erro de Input", "O Tempo Total, Janela e Baseline devem ser numeros validos.")
            return False
        return True

    def _apply_ui_state(self, state):
        is_busy = (state == 'disabled')
        self.is_running = is_busy
        status = tk.DISABLED if is_busy else tk.NORMAL
        self.btn_generate_csv.config(state=status)
        self.btn_generate_graphs.config(state=status)
        self.btn_generate_report.config(state=status)
        self.btn_open_folder.config(state=status)
        if self.hw_info["cuda_available"]:
            self.chk_cuda.config(state=status)
        self.btn_stop.config(state=tk.NORMAL if is_busy else tk.DISABLED)

    def _set_ui_state(self, state):
        if threading.current_thread() is threading.main_thread():
            self._apply_ui_state(state)
        else:
            self._post_ui_action("ui_state", state)

    # --- Workers ---

    def _start_processing(self):
        if not self._validate_inputs():
            return
        self._apply_ui_state('disabled')
        self.stop_event.clear()
        self._update_progress(0)
        self._update_status("Iniciando extracao TDAF-CSV...")

        total_time = float(self.total_time_minutes.get())
        win_min = float(self.window_minutes.get())
        baseline_min = float(self.baseline_minutes.get())
        notch = 60 if "60Hz" in self.powerline_loc.get() else 50
        topology = self.topology_var.get()
        use_cuda = bool(self.use_cuda_var.get())
        auto_fs = bool(self.auto_fs_var.get())

        proc_thread = threading.Thread(
            target=self._processing_worker,
            args=(self.base_path.get(), total_time, win_min, baseline_min, notch, topology, use_cuda, auto_fs),
            daemon=True,
        )
        proc_thread.start()

    def _processing_worker(self, base_path, total_time, win_min, baseline_min, notch, topology, use_cuda, auto_fs=True):
        t0 = time.perf_counter()
        try:
            processor = processing_logic.SignalProcessor(
                base_path=base_path,
                total_time_minutes=total_time,
                window_minutes=win_min,
                baseline_minutes=baseline_min,
                notch_freq=notch,
                topology=topology,
                gui_log_callback=self._log,
                stop_event=self.stop_event,
                use_cuda=use_cuda,
                auto_detect_fs=auto_fs,
            )
            processor.run_tdsf_extraction(
                progress_callback=self._update_progress,
                status_callback=self._update_status,
            )

            if not self.stop_event.is_set():
                elapsed = time.perf_counter() - t0
                self._log(f"\nProcessamento concluido com sucesso em {elapsed:.2f}s!")
                self._update_status(f"Processamento concluido em {elapsed:.2f}s.")
        except Exception as e:
            self._log(f"\nOcorreu um erro: {e}")
            self._log(traceback.format_exc())
            self._update_status("Erro durante o processamento.")
        finally:
            self._set_ui_state('normal')
            if self.stop_event.is_set():
                self._post_ui_action("clear_env")
            else:
                self._update_progress(0)

    def _start_plotting(self):
        if not self.base_path.get():
            messagebox.showerror("Erro de Input", "Por favor, selecione primeiro uma pasta base.")
            return

        selected_themes = []
        if self.theme_dark_var.get():
            selected_themes.append('Escuro')
        if self.theme_light_var.get():
            selected_themes.append('Claro')

        if not selected_themes:
            messagebox.showerror("Erro de Input", "Por favor, selecione pelo menos um tema para os graficos.")
            return

        selected_features = [group for group, var in self.feature_vars.items() if var.get()]

        if not selected_features:
            messagebox.showerror("Erro de Input", "Por favor, selecione pelo menos uma caracteristica para plotar.")
            return

        self._apply_ui_state('disabled')
        self.stop_event.clear()
        self._update_progress(0)
        self._update_status("Iniciando geracao de graficos...")

        pub_mode = bool(self.pub_export_var.get())
        plot_thread = threading.Thread(
            target=self._plotting_worker,
            args=(self.base_path.get(), selected_features, selected_themes, pub_mode),
            daemon=True,
        )
        plot_thread.start()

    def _plotting_worker(self, base_path, selected_features, selected_themes, pub_mode=False):
        t0 = time.perf_counter()
        dpi_val = 400 if pub_mode else 150
        try:
            # Pre-carrega todos os df_*.csv uma unica vez para todo o lote de graficos
            import glob as _glob
            features_path = Path(base_path) / "features"
            class_files = _glob.glob(str(features_path / "df_*.csv"))
            cached_dfs = plotting_logic._load_class_dataframes(class_files, gui_log_callback=self._log) if class_files else None

            total_steps = sum(
                2 if ('Stats' in fg or 'Bandpower' in fg) else 1
                for fg in selected_features
            )
            step = 0

            for feature_group in selected_features:
                if self.stop_event.is_set():
                    break
                self._log(f"--- A iniciar a Geracao de Graficos para {feature_group} ---")
                self._update_status(f"Plotando {feature_group} (escala linear)...")
                plotting_logic.plot_tdsf(
                    base_path, feature_group, themes_to_plot=selected_themes,
                    log_scale=False, gui_log_callback=self._log, cached_dfs=cached_dfs,
                    dpi=dpi_val, export_svg=pub_mode,
                )
                step += 1
                self._update_progress((step / max(1, total_steps)) * 100.0)

                if 'Stats' in feature_group or 'Bandpower' in feature_group:
                    if self.stop_event.is_set():
                        break
                    self._update_status(f"Plotando {feature_group} (escala logaritmica)...")
                    plotting_logic.plot_tdsf(
                        base_path, feature_group, themes_to_plot=selected_themes,
                        log_scale=True, gui_log_callback=self._log, cached_dfs=cached_dfs,
                        dpi=dpi_val, export_svg=pub_mode,
                    )
                    step += 1
                    self._update_progress((step / max(1, total_steps)) * 100.0)

            if not self.stop_event.is_set():
                elapsed = time.perf_counter() - t0
                self._log(f"\nPlotagem concluida com sucesso em {elapsed:.2f}s!")
                self._update_status(f"Plotagem concluida em {elapsed:.2f}s.")
        except Exception as e:
            self._log(f"\nOcorreu um erro durante a plotagem: {e}")
            self._log(traceback.format_exc())
            self._update_status("Erro durante a plotagem.")
        finally:
            self._set_ui_state('normal')
            if self.stop_event.is_set():
                self._post_ui_action("clear_env")
            else:
                self._update_progress(0)

    def _start_report_generation(self):
        if not self.base_path.get():
            messagebox.showerror("Erro de Input", "Por favor, selecione primeiro uma pasta base.")
            return
        self._apply_ui_state('disabled')
        self.stop_event.clear()
        self._update_progress(5)
        self._update_status("Gerando relatorio estatistico (OLS, ML e CPT)...")

        use_cuda = bool(self.use_cuda_var.get())
        report_thread = threading.Thread(
            target=self._report_worker,
            args=(
                self.base_path.get(),
                "Relatorio de analise eletrofisiologica gerado automaticamente pelo LacevApp.",
                use_cuda,
            ),
            daemon=True,
        )
        report_thread.start()

    def _report_worker(self, base_path, experiment_description, use_cuda):
        t0 = time.perf_counter()
        try:
            self._log("--- A iniciar a Geracao do Relatorio ---")
            json_path = report_logic.generate_html_report(
                base_path=base_path,
                experiment_description=experiment_description,
                gui_log_callback=self._log,
                use_cuda=use_cuda,
                stop_event=self.stop_event,
                progress_callback=self._update_progress,
            )
            if self.stop_event.is_set():
                return
            self._update_progress(100)
            elapsed = time.perf_counter() - t0
            self._log(f"\nDados do relatorio gerados com sucesso em {elapsed:.2f}s! Guardados em: {json_path}")
            self._log("\nPara visualizar o relatorio, faca o upload desse ficheiro JSON no site:")
            self._log("https://lacev-lab.com/LACEVApp-stat/")
            self._update_status(f"Relatorio concluido em {elapsed:.2f}s.")
            try:
                _open_url_safely("https://lacev-lab.com/LACEVApp-stat/")
            except Exception as e:
                self._log(f"Aviso: Nao foi possivel abrir o site automaticamente: {e}")
        except Exception as e:
            self._log(f"\nOcorreu um erro durante a geracao do relatorio: {e}")
            self._log(traceback.format_exc())
            self._update_status("Erro durante a geracao do relatorio.")
        finally:
            cuda_backend.release_gpu_memory()
            self._set_ui_state('normal')
            if self.stop_event.is_set():
                self._post_ui_action("clear_env")
            else:
                self._update_progress(0)


def _open_url_safely(url: str) -> None:
    """Abre URL no navegador do sistema sem herdar LD_LIBRARY_PATH interno do PyInstaller."""
    if sys.platform.startswith("linux") and hasattr(sys, "_MEIPASS"):
        import subprocess
        env = os.environ.copy()
        orig_ld = env.get("LD_LIBRARY_PATH_ORIG")
        if orig_ld is not None:
            env["LD_LIBRARY_PATH"] = orig_ld
        else:
            meipass = str(sys._MEIPASS)
            parts = [p for p in env.get("LD_LIBRARY_PATH", "").split(":") if p and not p.startswith(meipass)]
            if parts:
                env["LD_LIBRARY_PATH"] = ":".join(parts)
            else:
                env.pop("LD_LIBRARY_PATH", None)
        subprocess.Popen(
            ["xdg-open", url],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return
    import webbrowser
    webbrowser.open(url)


if __name__ == "__main__":
    if "--check-backend" in sys.argv:
        import json as _json
        print(_json.dumps(cuda_backend.get_backend_info(), indent=2))
        sys.exit(0)
    try:
        app = LacevApp()
        app.mainloop()
    except Exception as e:
        print("--- OCORREU UM ERRO CRITICO AO INICIAR O APLICATIVO ---")
        traceback.print_exc()
        print("---------------------------------------------------------")
        input("Pressione ENTER para fechar a janela...")
