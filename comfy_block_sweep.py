"""
comfy_block_sweep.py
────────────────────
ComfyUI block sweep — randomize sliders per node instance, fixed seed.

Each batch has its own:
  • seed
  • image count
  • filename prefix  (applied to SaveImage node AND sidecar filename)
  • node instance selection (by node ID from the workflow)

Fetches slider min/max/step from /object_info at runtime so ranges
always match whatever the node files declare.

For each image queued, writes a .txt sidecar alongside the image.

Prefix may contain a forward slash (e.g. "file/image") — the part before
the slash becomes a subfolder under the output directory.

Requirements:
    pip install websocket-client requests
    tkinter is included with standard Python on Windows
"""

import json
import os
import random
import threading
import time
import uuid
import tkinter as tk
from tkinter import ttk, scrolledtext

import requests
import websocket

from comfy_tools.common import (
    DEFAULT_COUNT,
    DEFAULT_DELAY,
    DEFAULT_PREFIX,
    DEFAULT_SERVER,
    DEFAULT_SEED,
    NODE_CLASSES,
    find_workflows,
    load_config,
    save_config,
    sanitize_prefix,
)

# ── Paths ──────────────────────────────────────────────────────────────────────

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
CONFIG_FILE = os.path.join(SCRIPT_DIR, "block_sweep_config.json")

# Inputs that must never be randomized
_SKIP_INPUTS = {"block_index", "txt_strength", "img_strength", "strength"}


# ── /object_info fetcher ───────────────────────────────────────────────────────

def fetch_slider_ranges(server: str) -> dict:
    """Returns {class_name: {param_name: {min, max, step}}}"""
    result = {cls: {} for cls in NODE_CLASSES}
    try:
        r = requests.get(f"http://{server}/object_info", timeout=8)
        r.raise_for_status()
        info = r.json()
        for cls in NODE_CLASSES:
            if cls not in info:
                continue
            node_info  = info[cls]
            all_inputs = {}
            all_inputs.update(node_info.get("input", {}).get("required", {}))
            all_inputs.update(node_info.get("input", {}).get("optional", {}))
            for param_name, param_def in all_inputs.items():
                if param_name in _SKIP_INPUTS:
                    continue
                if not isinstance(param_def, (list, tuple)) or len(param_def) < 2:
                    continue
                if param_def[0] != "FLOAT":
                    continue
                meta = param_def[1]
                if not isinstance(meta, dict):
                    continue
                if "min" in meta and "max" in meta:
                    result[cls][param_name] = {
                        "min":  float(meta["min"]),
                        "max":  float(meta["max"]),
                        "step": float(meta.get("step", 0.001)),
                    }
    except Exception as e:
        raise RuntimeError(f"Could not fetch /object_info from {server}: {e}")
    return result


def load_workflow_nodes(workflow: dict) -> list[dict]:
    """
    Return list of {id, class_type} from a workflow dict (API format).
    """
    nodes = []
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        cls = node.get("class_type", "")
        if cls in NODE_CLASSES:
            nodes.append({"id": node_id, "class_type": cls})
    return nodes


def randomize_node(ranges: dict, class_type: str) -> dict:
    """Randomize sliders for one node instance. Returns {param_name: value}."""
    values = {}
    sliders = ranges.get(class_type, {})
    for name, meta in sliders.items():
        lo      = meta["min"]
        hi      = meta["max"]
        step    = meta["step"]
        n_steps = int(round((hi - lo) / step))
        chosen  = random.randint(0, n_steps)
        val     = round(lo + chosen * step, 9)
        val     = max(lo, min(hi, val))
        values[name] = val
    return values


# ── Prefix / path helpers ──────────────────────────────────────────────────────

def split_prefix(prefix: str) -> tuple[str, str]:
    """
    Split "folder/name" -> ("folder", "name").
    "name" alone -> ("", "name").
    Normalises slashes to the OS separator.
    """
    prefix = prefix.replace("\\", "/")
    if "/" in prefix:
        folder, name = prefix.rsplit("/", 1)
        return folder, name
    return "", prefix


def sidecar_path(output_dir: str, prefix: str, img_num: int) -> str:
    """
    Build the full sidecar path, creating any needed subdirectories.
    prefix may contain slashes.
    """
    folder, name = split_prefix(prefix)
    if folder:
        base_dir = os.path.join(output_dir, *folder.split("/"))
    else:
        base_dir = output_dir
    os.makedirs(base_dir, exist_ok=True)
    return os.path.join(base_dir, f"{name}_{img_num:05d}.txt")


# ── Sidecar writer ─────────────────────────────────────────────────────────────

def write_sidecar(path: str, workflow_file: str, seed: int,
                  node_values: dict, ranges: dict):
    """
    node_values: {node_id: {class_type, sliders: {param: val}}}
    """
    lines = [
        f"Workflow : {workflow_file}",
        f"Seed     : {seed}",
        "",
    ]
    for node_id, info in node_values.items():
        cls     = info["class_type"]
        sliders = info["sliders"]
        if not sliders:
            continue
        lines.append(f"[ {cls} (id={node_id}) ]")
        for name, val in sliders.items():
            lines.append(f"  {name:<20}  {val:+.4f}")
        lines.append("")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


# ── Engine ─────────────────────────────────────────────────────────────────────

class SweepEngine:
    def __init__(self, log_fn, done_fn):
        self.log      = log_fn
        self.done     = done_fn
        self.timer    = None
        self.timer_lk = threading.Lock()
        self.busy     = False
        self.running  = False
        self.ws_app   = None

        self.server        = DEFAULT_SERVER
        self.delay         = DEFAULT_DELAY
        self.workflow_file = None
        self.output_dir    = SCRIPT_DIR
        self.ranges        = {}
        self.queue         = []
        self.q_idx         = 0
        self.img_idx       = 0

    def start(self, server, delay, workflow_file, batches, output_dir=None):
        self.server        = server
        self.delay         = delay
        self.workflow_file = workflow_file
        self.output_dir    = output_dir if output_dir else SCRIPT_DIR
        self.running       = True
        self.busy          = False

        self.queue = []
        for b in batches:
            if b["count"] < 1 or not b["nodes"]:
                continue
            self.queue.append({
                "seed":   b["seed"],
                "count":  b["count"],
                "prefix": b.get("prefix", ""),
                # nodes is now list of {id, class_type}
                "nodes":  b["nodes"],
            })
        if not self.queue:
            self.log("❌ No valid batches configured.")
            self.done()
            return

        self.q_idx   = 0
        self.img_idx = 0

        try:
            self.ranges = fetch_slider_ranges(server)
        except RuntimeError as e:
            self.log(f"❌ {e}")
            self.done()
            return

        total_sliders = sum(len(v) for v in self.ranges.values())
        if total_sliders == 0:
            self.log("❌ No FLOAT sliders found in /object_info for known node classes.")
            self.done()
            return

        total_images = sum(b["count"] for b in self.queue)
        self.log("=" * 52)
        self.log("  ComfyUI Block Sweep")
        self.log(f"  Workflow : {workflow_file}")
        self.log(f"  Batches  : {len(self.queue)}  ({total_images} total images)")
        for i, b in enumerate(self.queue, 1):
            node_summary = ", ".join(f"{n['class_type']}(id={n['id']})" for n in b["nodes"][:4])
            if len(b["nodes"]) > 4:
                node_summary += f" +{len(b['nodes'])-4} more"
            self.log(f"  Batch {i}: seed={b['seed']}  images={b['count']}  prefix={b['prefix'] or '(default)'}  nodes=[{node_summary}]")
        self.log(f"  Sliders  : {total_sliders} found")
        self.log("=" * 52)

        t = threading.Thread(target=self._connect, daemon=True)
        t.start()

    def stop(self):
        self.running = False
        self._cancel_timer()
        if self.ws_app:
            try:
                self.ws_app.close()
            except Exception:
                pass
        self.log("⏹  Stopped by user.")
        self.done()

    def _connect(self):
        client_id = str(uuid.uuid4())
        url = f"ws://{self.server}/ws?clientId={client_id}"
        self.ws_app = websocket.WebSocketApp(
            url,
            on_open=self._on_open,
            on_message=self._on_message,
            on_error=self._on_error,
            on_close=self._on_close,
        )
        self.ws_app.run_forever(ping_interval=30, ping_timeout=10)

    def _on_open(self, ws):
        self.log(f"🟢 Connected to ComfyUI at {self.server}")
        self._trigger()

    def _on_message(self, ws, raw):
        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            return

        msg_type = msg.get("type")
        data     = msg.get("data", {})

        if msg_type == "execution_start":
            self.log("🚀 Generation started")
            self._cancel_timer()
            self.busy = True

        elif msg_type == "status":
            qr = data.get("status", {}).get("exec_info", {}).get("queue_remaining")
            if qr == 0 and self.busy:
                self.log("✔  Generation finished")
                self.busy = False
                if self.running:
                    self._start_timer()
            elif qr is not None and qr > 0:
                self._cancel_timer()
                self.busy = True

        elif msg_type == "execution_error":
            self.log(f"⚠  Execution error — retrying in {self.delay}s")
            self.busy = False
            if self.running:
                self._start_timer()

    def _on_error(self, ws, error):
        self.log(f"WebSocket error: {error}")

    def _on_close(self, ws, code, msg):
        if not self.running:
            return
        self.log("WebSocket closed — reconnecting in 5s …")
        time.sleep(5)
        if self.running:
            self._connect()

    def _cancel_timer(self):
        with self.timer_lk:
            if self.timer:
                self.timer.cancel()
                self.timer = None

    def _start_timer(self):
        self._cancel_timer()
        with self.timer_lk:
            self.log(f"🕒 Next generation in {self.delay}s …")
            self.timer = threading.Timer(self.delay, self._trigger)
            self.timer.daemon = True
            self.timer.start()

    def _trigger(self):
        if not self.running:
            return

        while self.q_idx < len(self.queue) and self.img_idx >= self.queue[self.q_idx]["count"]:
            self.q_idx  += 1
            self.img_idx = 0

        if self.q_idx >= len(self.queue):
            self.log("🏁 All batches complete.")
            self.running = False
            self.done()
            return

        batch   = self.queue[self.q_idx]
        img_num = self.img_idx + 1
        total   = batch["count"]
        self.log(f"⏱  Batch {self.q_idx + 1}  image {img_num}/{total}  seed={batch['seed']}")

        try:
            path = os.path.join(SCRIPT_DIR, self.workflow_file)
            with open(path, "r", encoding="utf-8") as f:
                workflow = json.load(f)

            # Randomize each active node instance independently
            node_values = {}
            for node_info in batch["nodes"]:
                nid = node_info["id"]
                cls = node_info["class_type"]
                sliders = randomize_node(self.ranges, cls)
                node_values[nid] = {"class_type": cls, "sliders": sliders}

            # Determine effective prefix
            prefix = batch.get("prefix", "").strip()
            if not prefix:
                for node in workflow.values():
                    if isinstance(node, dict) and node.get("class_type") in ("SaveImage", "Image Save"):
                        prefix = node.get("inputs", {}).get("filename_prefix", DEFAULT_PREFIX) or DEFAULT_PREFIX
                        break
            if not prefix:
                prefix = DEFAULT_PREFIX

            # Apply to workflow
            for node_id, node in workflow.items():
                if not isinstance(node, dict):
                    continue
                inputs = node.get("inputs", {})
                cls    = node.get("class_type", "")

                # Fix seed
                for key in ("seed", "noise_seed"):
                    if key in inputs and isinstance(inputs[key], int):
                        inputs[key] = batch["seed"]

                # Apply randomized sliders for this specific node instance
                if node_id in node_values:
                    for name, val in node_values[node_id]["sliders"].items():
                        if name in inputs:
                            inputs[name] = val

                # Override filename prefix on SaveImage
                if batch.get("prefix") and cls in ("SaveImage", "Image Save"):
                    inputs["filename_prefix"] = prefix

            # Queue prompt
            client_id = str(uuid.uuid4())
            payload   = {"prompt": workflow, "client_id": client_id}
            r = requests.post(f"http://{self.server}/prompt", json=payload, timeout=10)
            r.raise_for_status()
            pid = r.json()["prompt_id"]

            # Write sidecar next to images
            sc_path = sidecar_path(self.output_dir, prefix, img_num)
            write_sidecar(sc_path, self.workflow_file, batch["seed"],
                          node_values, self.ranges)

            self.log(f"✅ Queued image {img_num}/{total}  (id={pid[:8]}…)  → {os.path.basename(sc_path)}")
            self.img_idx += 1

        except Exception as e:
            self.log(f"❌ {e}")


# ── UI ─────────────────────────────────────────────────────────────────────────

class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("ComfyUI Block Sweep")
        self.resizable(True, True)
        self.minsize(680, 580)
        self.configure(bg="#1e1e1e")

        self.cfg         = load_config(CONFIG_FILE)
        self.engine      = SweepEngine(self._log, self._on_done)
        self._batch_rows = []
        self._wf_nodes   = []   # [{id, class_type}] from loaded workflow

        self._build_ui()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self):
        PAD  = 8
        BG   = "#1e1e1e"
        BG2  = "#2d2d2d"
        BG3  = "#252525"
        FG   = "#d4d4d4"
        ACC  = "#4ec9b0"
        FONT = ("Consolas", 9)

        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TFrame",    background=BG)
        style.configure("TLabel",    background=BG,  foreground=FG,  font=FONT)
        style.configure("TEntry",    fieldbackground=BG2, foreground=FG,
                        insertcolor=FG, font=FONT, relief="flat")
        style.configure("TScrollbar", background=BG2, troughcolor=BG, arrowcolor=FG)

        # ── Top bar ────────────────────────────────────────────────────────────
        top = ttk.Frame(self, padding=(PAD, PAD, PAD, 4))
        top.pack(fill="x")

        ttk.Label(top, text="Server:").pack(side="left")
        self.sv_server = tk.StringVar(value=self.cfg.get("server", DEFAULT_SERVER))
        ttk.Entry(top, textvariable=self.sv_server, width=22).pack(side="left", padx=(4, 12))

        ttk.Label(top, text="Delay (s):").pack(side="left")
        self.sv_delay = tk.StringVar(value=str(self.cfg.get("delay", DEFAULT_DELAY)))
        ttk.Entry(top, textvariable=self.sv_delay, width=6).pack(side="left", padx=(4, 12))

        tk.Button(top, text="⟳ Refresh", font=FONT, bg=BG2, fg=FG,
                  relief="flat", activebackground="#3a3a3a", activeforeground=FG,
                  cursor="hand2", command=self._refresh_workflows
                  ).pack(side="left", padx=(0, 6))

        self.btn_start = tk.Button(
            top, text="▶  Start", font=("Consolas", 9, "bold"),
            bg="#1a6b4a", fg="white", relief="flat",
            activebackground="#1e7d56", activeforeground="white",
            cursor="hand2", command=self._start, width=10)
        self.btn_start.pack(side="right", padx=(4, 0))

        self.btn_stop = tk.Button(
            top, text="■  Stop", font=("Consolas", 9, "bold"),
            bg="#6b1a1a", fg="white", relief="flat",
            activebackground="#7d1e1e", activeforeground="white",
            cursor="hand2", command=self._stop, width=10, state="disabled")
        self.btn_stop.pack(side="right", padx=(4, 0))

        # ── Workflow selector ──────────────────────────────────────────────────
        wf_frame = ttk.Frame(self, padding=(PAD, 4, PAD, 4))
        wf_frame.pack(fill="x")

        ttk.Label(wf_frame, text="Workflow", font=("Consolas", 9, "bold"),
                  foreground=ACC).pack(side="left")

        self.sv_workflow = tk.StringVar()
        self.wf_combo = ttk.Combobox(wf_frame, textvariable=self.sv_workflow,
                                      font=FONT, state="readonly", width=46)
        self.wf_combo.pack(side="left", padx=(8, 6))
        self.wf_combo.bind("<<ComboboxSelected>>", lambda e: self._load_workflow_nodes())

        tk.Button(wf_frame, text="Load nodes", font=FONT, bg=BG2, fg=FG,
                  relief="flat", activebackground="#3a3a3a", activeforeground=FG,
                  cursor="hand2", command=self._load_workflow_nodes
                  ).pack(side="left")

        self._populate_workflows()

        # ── Output folder ──────────────────────────────────────────────────────
        out_frame = ttk.Frame(self, padding=(PAD, 0, PAD, 4))
        out_frame.pack(fill="x")

        ttk.Label(out_frame, text="Output folder", font=("Consolas", 9, "bold"),
                  foreground=ACC).pack(side="left")

        self.sv_output_dir = tk.StringVar(value=self.cfg.get("output_dir", ""))
        ttk.Entry(out_frame, textvariable=self.sv_output_dir,
                  font=FONT, width=50).pack(side="left", padx=(8, 6))

        tk.Button(out_frame, text="Browse…", font=FONT, bg=BG2, fg=FG,
                  relief="flat", activebackground="#3a3a3a", activeforeground=FG,
                  cursor="hand2", command=self._browse_output_dir
                  ).pack(side="left")

        # ── Batch list ─────────────────────────────────────────────────────────
        batch_outer = ttk.Frame(self, padding=(PAD, 4, PAD, 0))
        batch_outer.pack(fill="both", expand=True)

        batch_hdr = tk.Frame(batch_outer, bg=BG)
        batch_hdr.pack(fill="x")
        ttk.Label(batch_hdr, text="Batches", font=("Consolas", 9, "bold"),
                  foreground=ACC).pack(side="left", pady=(0, 2))
        tk.Button(batch_hdr, text="+ Add Batch", font=FONT, bg=BG2, fg=FG,
                  relief="flat", activebackground="#3a3a3a", activeforeground=FG,
                  cursor="hand2", command=self._add_batch
                  ).pack(side="left", padx=(8, 0))

        canvas_frame = tk.Frame(batch_outer, bg=BG)
        canvas_frame.pack(fill="both", expand=True)

        self.batch_canvas = tk.Canvas(canvas_frame, bg=BG, highlightthickness=0)
        sb = ttk.Scrollbar(canvas_frame, orient="vertical", command=self.batch_canvas.yview)
        self.batch_canvas.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.batch_canvas.pack(side="left", fill="both", expand=True)

        self.batch_inner = tk.Frame(self.batch_canvas, bg=BG)
        self._canvas_win = self.batch_canvas.create_window((0, 0), window=self.batch_inner, anchor="nw")
        self.batch_inner.bind("<Configure>", lambda e: self.batch_canvas.configure(
            scrollregion=self.batch_canvas.bbox("all")))
        self.batch_canvas.bind("<Configure>", lambda e: self.batch_canvas.itemconfig(
            self._canvas_win, width=e.width))
        self.batch_canvas.bind_all("<MouseWheel>", lambda e: self.batch_canvas.yview_scroll(
            int(-1 * (e.delta / 120)), "units"))

        # ── Range display ──────────────────────────────────────────────────────
        status_frame = ttk.Frame(self, padding=(PAD, 4, PAD, 4))
        status_frame.pack(fill="x")

        ttk.Label(status_frame, text="Node ranges", font=("Consolas", 9, "bold"),
                  foreground=ACC).pack(anchor="w", pady=(0, 2))

        self.status_box = tk.Text(
            status_frame, height=4, font=("Consolas", 8),
            bg=BG2, fg=FG, relief="flat", state="disabled", wrap="none")
        self.status_box.pack(fill="x")
        self.status_box.tag_config("head", foreground=ACC)
        self.status_box.tag_config("dim",  foreground="#808080")

        tk.Button(status_frame, text="Fetch ranges from ComfyUI", font=FONT,
                  bg=BG2, fg=FG, relief="flat",
                  activebackground="#3a3a3a", activeforeground=FG,
                  cursor="hand2", command=self._fetch_and_show_ranges
                  ).pack(anchor="w", pady=(4, 0))

        # ── Log ────────────────────────────────────────────────────────────────
        log_frame = ttk.Frame(self, padding=(PAD, 4, PAD, PAD))
        log_frame.pack(fill="x")

        ttk.Label(log_frame, text="Log", font=("Consolas", 9, "bold"),
                  foreground=ACC).pack(anchor="w")

        self.log_box = scrolledtext.ScrolledText(
            log_frame, height=8, font=("Consolas", 8),
            bg=BG3, fg=FG, insertbackground=FG,
            relief="flat", state="disabled", wrap="word")
        self.log_box.pack(fill="x")

        self.log_box.tag_config("green",  foreground="#4ec9b0")
        self.log_box.tag_config("yellow", foreground="#dcdcaa")
        self.log_box.tag_config("red",    foreground="#f44747")
        self.log_box.tag_config("dim",    foreground="#808080")

        saved_batches = self.cfg.get("batches", [])
        if saved_batches:
            for b in saved_batches:
                self._add_batch(b)
        else:
            self._add_batch()

    # ── Workflow ───────────────────────────────────────────────────────────────

    def _browse_output_dir(self):
        from tkinter import filedialog
        folder = filedialog.askdirectory(title="Select sidecar output folder")
        if folder:
            self.sv_output_dir.set(folder)

    def _populate_workflows(self):
        files = find_workflows(SCRIPT_DIR)
        self.wf_combo["values"] = files
        saved = self.cfg.get("workflow", "")
        if saved in files:
            self.sv_workflow.set(saved)
        elif files:
            self.sv_workflow.set(files[0])

    def _refresh_workflows(self):
        self._save_state()
        self._populate_workflows()
        self._log("⟳ Workflow list refreshed.")

    def _load_workflow_nodes(self):
        wf = self.sv_workflow.get()
        if not wf:
            return
        path = os.path.join(SCRIPT_DIR, wf)
        try:
            with open(path, "r", encoding="utf-8") as f:
                workflow = json.load(f)
            self._wf_nodes = load_workflow_nodes(workflow)
            self._log(f"Loaded {len(self._wf_nodes)} block-control nodes from {wf}")
            # Refresh node checkboxes in all batch rows
            for row in self._batch_rows:
                self._rebuild_node_checks(row)
        except Exception as e:
            self._log(f"❌ Could not load workflow: {e}")

    # ── Batch rows ─────────────────────────────────────────────────────────────

    def _add_batch(self, saved: dict = None):
        BG   = "#1e1e1e"
        BG2  = "#2d2d2d"
        FG   = "#d4d4d4"
        ACC  = "#4ec9b0"
        FONT = ("Consolas", 9)

        if saved is None:
            saved = {}

        idx   = len(self._batch_rows) + 1
        frame = tk.Frame(self.batch_inner, bg=BG2, pady=4, padx=6,
                         highlightthickness=1, highlightbackground="#3a3a3a")
        frame.pack(fill="x", pady=3)

        hdr = tk.Frame(frame, bg=BG2)
        hdr.pack(fill="x")
        lbl = tk.Label(hdr, text=f"Batch {idx}", bg=BG2, fg=ACC,
                 font=("Consolas", 9, "bold"))
        lbl.pack(side="left")

        remove_btn = tk.Button(hdr, text="✕ Remove", font=FONT, bg=BG2, fg="#f44747",
                  relief="flat", activebackground=BG2, activeforeground="#ff6666",
                  cursor="hand2")
        remove_btn.pack(side="right")

        fields = tk.Frame(frame, bg=BG2)
        fields.pack(fill="x", pady=(2, 2))

        tk.Label(fields, text="Seed:", bg=BG2, fg=FG, font=FONT).pack(side="left")
        sv_seed = tk.StringVar(value=str(saved.get("seed", DEFAULT_SEED)))
        tk.Entry(fields, textvariable=sv_seed, width=10,
                 bg=BG, fg=FG, insertbackground=FG,
                 relief="flat", font=FONT).pack(side="left", padx=(4, 12))

        tk.Label(fields, text="Images:", bg=BG2, fg=FG, font=FONT).pack(side="left")
        sv_count = tk.StringVar(value=str(saved.get("count", DEFAULT_COUNT)))
        tk.Entry(fields, textvariable=sv_count, width=6,
                 bg=BG, fg=FG, insertbackground=FG,
                 relief="flat", font=FONT).pack(side="left", padx=(4, 12))

        tk.Label(fields, text="Prefix:", bg=BG2, fg=FG, font=FONT).pack(side="left")
        sv_prefix = tk.StringVar(value=saved.get("prefix", DEFAULT_PREFIX))
        tk.Entry(fields, textvariable=sv_prefix, width=22,
                 bg=BG, fg=FG, insertbackground=FG,
                 relief="flat", font=FONT).pack(side="left", padx=(4, 0))

        # Node checkboxes frame
        nodes_outer = tk.Frame(frame, bg=BG2)
        nodes_outer.pack(fill="x", pady=(2, 0))
        tk.Label(nodes_outer, text="Nodes:", bg=BG2, fg="#808080",
                 font=FONT).pack(anchor="w")
        nodes_frame = tk.Frame(nodes_outer, bg=BG2)
        nodes_frame.pack(fill="x")

        row = {
            "frame":        frame,
            "sv_seed":      sv_seed,
            "sv_count":     sv_count,
            "sv_prefix":    sv_prefix,
            "nodes_frame":  nodes_frame,
            "node_vars":    {},
            "label":        lbl,
            "saved_nodes":  saved.get("nodes", []),
        }
        remove_btn.config(command=lambda r=row: self._remove_batch(r))
        self._batch_rows.append(row)
        self._rebuild_node_checks(row)

    def _rebuild_node_checks(self, row):
        BG2  = "#2d2d2d"
        FG   = "#d4d4d4"
        FONT = ("Consolas", 9)

        frame = row["nodes_frame"]
        for w in frame.winfo_children():
            w.destroy()
        row["node_vars"] = {}

        saved_ids = {n["id"] if isinstance(n, dict) else n
                     for n in row.get("saved_nodes", [])}

        for node_info in self._wf_nodes:
            nid = node_info["id"]
            cls = node_info["class_type"]
            short = (cls
                     .replace("FluxD0D5Block",       "D0-D5")
                     .replace("FluxD6D12Block",      "D6-D12")
                     .replace("FluxD13D18Block",     "D13-D18")
                     .replace("FluxS0S5Block",       "S0-S5")
                     .replace("FluxS6S12Block",      "S6-S12")
                     .replace("FluxS13S20Block",     "S13-S20")
                     .replace("FluxS21S28Block",     "S21-S28")
                     .replace("FluxS29S37Block",     "S29-S37")
                     .replace("FluxDoubleBlockLoRA", "DblLoRA")
                     .replace("FluxSingleBlockLoRA", "SglLoRA"))
            label = f"{short}#{nid}"
            default_on = (not saved_ids) or (nid in saved_ids)
            var = tk.BooleanVar(value=default_on)
            cb = tk.Checkbutton(frame, variable=var, text=label,
                           bg=BG2, fg=FG, activebackground=BG2, activeforeground=FG,
                           selectcolor="#1e1e1e", font=FONT, relief="flat")
            cb.grid(row=len(row["node_vars"]) // 8,
                    column=len(row["node_vars"]) % 8,
                    sticky="w", padx=(4, 0), pady=1)
            row["node_vars"][nid] = {"var": var, "class_type": cls}

    def _remove_batch(self, row):
        row["frame"].destroy()
        if row in self._batch_rows:
            self._batch_rows.remove(row)
        self._renumber_batches()

    def _renumber_batches(self):
        for i, row in enumerate(self._batch_rows, 1):
            row["label"].config(text=f"Batch {i}")

    # ── Range display ──────────────────────────────────────────────────────────

    def _fetch_and_show_ranges(self):
        server = self.sv_server.get()
        self._log(f"Fetching /object_info from {server} …")

        def _fetch():
            try:
                ranges = fetch_slider_ranges(server)
                self.after(0, lambda: self._show_ranges(ranges))
            except RuntimeError as e:
                self.after(0, lambda: self._log(f"❌ {e}"))

        threading.Thread(target=_fetch, daemon=True).start()

    def _show_ranges(self, ranges: dict):
        self.status_box.config(state="normal")
        self.status_box.delete("1.0", "end")
        any_found = False
        for cls in NODE_CLASSES:
            sliders = ranges.get(cls, {})
            if not sliders:
                continue
            any_found = True
            self.status_box.insert("end", f"{cls}\n", "head")
            for name, meta in sliders.items():
                line = f"  {name:<20}  min {meta['min']:+.4f}  max {meta['max']:+.4f}  step {meta['step']}\n"
                self.status_box.insert("end", line, "dim")
        if not any_found:
            self.status_box.insert("end", "No matching node classes found in /object_info.\n", "dim")
        self.status_box.config(state="disabled")
        self._log("✔  Ranges loaded.")

    # ── State ──────────────────────────────────────────────────────────────────

    def _collect_state(self) -> dict:
        batches = []
        for row in self._batch_rows:
            try:
                seed  = int(row["sv_seed"].get())
                count = int(row["sv_count"].get())
            except ValueError:
                seed, count = DEFAULT_SEED, DEFAULT_COUNT
            nodes = [
                {"id": nid, "class_type": info["class_type"]}
                for nid, info in row["node_vars"].items()
                if info["var"].get()
            ]
            batches.append({
                "seed":   seed,
                "count":  count,
                "prefix": row["sv_prefix"].get().strip(),
                "nodes":  nodes,
            })
        return {
            "server":     self.sv_server.get(),
            "delay":      self._int(self.sv_delay, DEFAULT_DELAY),
            "workflow":   self.sv_workflow.get(),
            "output_dir": self.sv_output_dir.get().strip(),
            "batches":    batches,
        }

    def _save_state(self):
        state = self._collect_state()
        save_config(state, CONFIG_FILE)
        self.cfg = state

    # ── Actions ────────────────────────────────────────────────────────────────

    def _start(self):
        self._save_state()

        workflow = self.sv_workflow.get()
        if not workflow:
            self._log("❌ No workflow selected.")
            return

        try:
            delay = int(self.sv_delay.get())
        except ValueError:
            self._log("❌ Invalid delay value.")
            return

        if not self._wf_nodes:
            self._load_workflow_nodes()
            if not self._wf_nodes:
                self._log("❌ No block-control nodes found. Load the workflow first.")
                return

        state   = self._collect_state()
        batches = state["batches"]

        if not batches:
            self._log("❌ No batches configured.")
            return

        for i, b in enumerate(batches, 1):
            if b["count"] < 1:
                self._log(f"❌ Batch {i}: images must be at least 1.")
                return
            if not b["nodes"]:
                self._log(f"❌ Batch {i}: select at least one node.")
                return

        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")

        output_dir = state["output_dir"] or SCRIPT_DIR
        self.engine.start(
            server        = state["server"],
            delay         = delay,
            workflow_file = workflow,
            batches       = batches,
            output_dir    = output_dir,
        )

    def _stop(self):
        self.engine.stop()

    def _on_done(self):
        self.after(0, lambda: self.btn_start.config(state="normal"))
        self.after(0, lambda: self.btn_stop.config(state="disabled"))

    def _on_close(self):
        self._save_state()
        self.engine.stop()
        self.destroy()

    def _int(self, sv, default):
        try:
            return int(sv.get())
        except ValueError:
            return default

    def _log(self, text: str):
        def _write():
            self.log_box.config(state="normal")
            tag = "dim"
            if any(c in text for c in ("🟢", "✅", "✔", "🏁")):
                tag = "green"
            elif any(c in text for c in ("⚠", "❌", "ERROR")):
                tag = "red"
            elif any(c in text for c in ("🚀", "⏱", "▶", "🕒")):
                tag = "yellow"
            self.log_box.insert("end", text + "\n", tag)
            self.log_box.see("end")
            self.log_box.config(state="disabled")
        self.after(0, _write)


# ── Entry point ────────────────────────────────────────────────────────────────

def main() -> None:
    app = App()
    app.mainloop()


if __name__ == "__main__":
    main()
