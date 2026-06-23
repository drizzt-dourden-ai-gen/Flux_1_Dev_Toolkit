# Flux 1 Dev Toolkit

A set of ComfyUI custom nodes and desktop tools for per-block control of Flux.1-Dev.

---

## Custom Nodes

Install by copying the `custom_nodes/` files into your ComfyUI `custom_nodes` folder and restarting ComfyUI.

### D-Block Control Nodes

Three nodes covering all 19 double-stream blocks. Each block has two sliders: `txt` (text stream) and `img` (image stream). Range `±0.02`, step `0.001`.

- **Flux D-Block Control (D0–D5)** — Early blocks. Global composition, subject placement, scene structure.
- **Flux D-Block Control (D6–D12)** — Mid blocks. Regional detail, subject/background relationship.
- **Flux D-Block Control (D13–D18)** — Late blocks. Detail refinement, texture transitions.

### S-Block Control Nodes

Five nodes covering all 38 single-stream blocks. One `img` slider per block. Range `±0.02`, step `0.001`.

- **Flux S-Block Control (S0–S5)** — Coarse structure.
- **Flux S-Block Control (S6–S12)** — Mid-level detail.
- **Flux S-Block Control (S13–S20)** — High-level detail, identity, anatomy.
- **Flux S-Block Control (S21–S28)** — Micro-detail, fine texture.
- **Flux S-Block Control (S29–S37)** — Final polish, edge and lighting cleanup.

### LoRA Emulator Nodes

Per-sublayer intervention at a deeper level than the block control nodes. These hook into individual attention and MLP sublayers within each block during the forward pass. Each node targets a single block by index.

- **Flux Double Block LoRA Emulator** — Covers D-blocks (0–18). Separate `txt_strength` and `img_strength` global multipliers. Ten sublayers: `img_attn_qkv`, `img_attn_proj`, `img_mlp_0`, `img_mlp_2`, `img_mod_lin`, and the same five for txt stream. Each sublayer has a `delta` and `alpha` slider.
- **Flux Single Block LoRA Emulator** — Covers S-blocks (0–37). Three sublayers: `linear1`, `linear2`, `modulation_lin`. Each has `delta` and `alpha`.

**Note:** The block control nodes and LoRA emulator nodes are independent. They can be used separately or together. They produce different results because they intervene at different points in the forward pass — block nodes scale stream outputs, LoRA emulator nodes modify sublayer outputs directly.

---

## Desktop Tools

Located in `tools/`. Require Python with `requests` and `websocket-client` installed.

```
pip install -r requirements.txt
```

### ComfyUI Block Sweep (`comfy_block_sweep.py`)

Randomizes block control sliders across multiple batches and logs results to sidecar `.txt` files alongside each generated image.

**Workflow format:** Export your workflow using ComfyUI's API format (Settings → Dev Mode → Save API Format). The sweep tool requires this format, not the standard graph save.

**Usage:**
1. Run the tool and select your workflow from the dropdown.
2. Click **Load nodes** to detect block control nodes by their node IDs.
3. Configure batches — seed, image count, filename prefix, and which nodes to randomize.
4. Set the output folder to your ComfyUI output directory so sidecars land next to images.
5. Click **Start**.

The prefix field supports subfolders (`file/image` creates a `file` subfolder and uses `image` as the filename prefix).

### ComfyUI Batch UI (`comfy_batch_ui.py`)

Multi-workflow batch runner with seed ranges and prefix control.

### Desktop Shortcuts

On Windows, run `create_shortcuts.py` from the `tools/` folder to create desktop shortcuts that launch the tools without a console window.

---

## Notes

- All block nodes and LoRA emulator nodes chain via `model` and `clip` in/out. Connect them in any order.
- Early D-blocks (D0–D4) are sensitive. Small values produce large changes. D0 in particular has significant influence over composition and style.
- The LoRA emulator nodes require delta values above `0.001` to produce visible changes. The `alpha` slider scales the delta — both need to be non-zero to have effect.
- Sweep all nodes simultaneously at wide ranges will produce noise. Test one node at a time to map effects before combining.

---

## Requirements

- ComfyUI with Flux.1-Dev model
- Python 3.10+
- `requests`, `websocket-client` (for desktop tools)
