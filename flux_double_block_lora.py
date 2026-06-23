# comfyui/custom_nodes/flux_double_block_lora.py
# Per-sublayer LoRA emulator for Flux double stream blocks (D0–D18)
# Separate txt_strength and img_strength replace the need for D-block nodes.

from __future__ import annotations
import contextlib


_DOUBLE_SUBLAYERS = [
    "img_attn_qkv",
    "img_attn_proj",
    "img_mlp_0",
    "img_mlp_2",
    "img_mod_lin",
    "txt_attn_qkv",
    "txt_attn_proj",
    "txt_mlp_0",
    "txt_mlp_2",
    "txt_mod_lin",
]

_ATTR_MAP = {
    "img_attn_qkv":  ("img_attn", "qkv"),
    "img_attn_proj": ("img_attn", "proj"),
    "img_mlp_0":     ("img_mlp",  0),
    "img_mlp_2":     ("img_mlp",  2),
    "img_mod_lin":   ("img_mod",  "lin"),
    "txt_attn_qkv":  ("txt_attn", "qkv"),
    "txt_attn_proj": ("txt_attn", "proj"),
    "txt_mlp_0":     ("txt_mlp",  0),
    "txt_mlp_2":     ("txt_mlp",  2),
    "txt_mod_lin":   ("txt_mod",  "lin"),
}

_TXT_KEYS = {"txt_attn_qkv", "txt_attn_proj", "txt_mlp_0", "txt_mlp_2", "txt_mod_lin"}
_IMG_KEYS = {"img_attn_qkv", "img_attn_proj", "img_mlp_0", "img_mlp_2", "img_mod_lin"}


def _resolve(block, parent_attr, child):
    parent = getattr(block, parent_attr, None)
    if parent is None:
        return None
    if isinstance(child, int):
        try:
            return parent[child]
        except Exception:
            return None
    return getattr(parent, child, None)


@contextlib.contextmanager
def _temporary_patch(block, sublayer_params, txt_strength, img_strength):
    hooks = []
    for key, (delta, alpha) in sublayer_params.items():
        if abs(delta) < 1e-9:
            continue
        parent_attr, child = _ATTR_MAP[key]
        linear = _resolve(block, parent_attr, child)
        if linear is None:
            continue

        strength = txt_strength if key in _TXT_KEYS else img_strength

        def make_hook(d, a, s):
            def hook(module, input, output):
                return output + (d * a * s)
            return hook

        h = linear.register_forward_hook(make_hook(delta, alpha, strength))
        hooks.append(h)
    try:
        yield
    finally:
        for h in hooks:
            h.remove()


def _make_block_patch(sublayer_params, txt_strength, img_strength):
    def patch(args, extra_options):
        original_block = extra_options["original_block"]
        block = None
        try:
            for cell in original_block.__closure__ or []:
                try:
                    obj = cell.cell_contents
                    if hasattr(obj, "img_attn") and hasattr(obj, "txt_attn"):
                        block = obj
                        break
                except ValueError:
                    continue
        except Exception:
            pass

        if block is None:
            return original_block(args)

        with _temporary_patch(block, sublayer_params, txt_strength, img_strength):
            return original_block(args)

    return patch


def _make_wrapper(block_index, sublayer_params, txt_strength, img_strength, existing_wrapper=None):
    def wrapper(apply_model_fn, args):
        c = args["c"]
        to = c.get("transformer_options", {})

        patches_replace = dict(to.get("patches_replace", {}))
        dit = dict(patches_replace.get("dit", {}))
        dit[("double_block", block_index)] = _make_block_patch(sublayer_params, txt_strength, img_strength)
        patches_replace["dit"] = dit
        to = dict(to)
        to["patches_replace"] = patches_replace
        args["c"] = dict(c)
        args["c"]["transformer_options"] = to

        if existing_wrapper is not None:
            return existing_wrapper(apply_model_fn, args)
        return apply_model_fn(args["input"], args["timestep"], **args["c"])

    return wrapper


class FluxDoubleBlockLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        s_delta    = {"default": 0.0, "min": -0.1, "max": 0.1,  "step": 0.001, "display": "slider"}
        s_alpha    = {"default": 1.0, "min":  0.9, "max": 1.1,  "step": 0.001,   "display": "slider"}
        s_strength = {"default": 1.0, "min":  0.9, "max": 1.1,  "step": 0.001,   "display": "slider"}

        required = {
            "model":        ("MODEL",),
            "clip":         ("CLIP",),
            "block_index":  ("INT",   {"default": 0, "min": 0, "max": 18, "step": 1}),
            "txt_strength": ("FLOAT", s_strength),
            "img_strength": ("FLOAT", s_strength),
        }
        optional = {}
        for key in _DOUBLE_SUBLAYERS:
            optional[f"{key}_delta"] = ("FLOAT", s_delta)
            optional[f"{key}_alpha"] = ("FLOAT", s_alpha)

        return {"required": required, "optional": optional}

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION     = "apply"
    CATEGORY     = "flux/lora_emulator"

    def apply(self, model, clip, block_index, txt_strength, img_strength, **kwargs):
        sublayer_params = {
            key: (kwargs.get(f"{key}_delta", 0.0),
                  kwargs.get(f"{key}_alpha", 1.0))
            for key in _DOUBLE_SUBLAYERS
        }

        if all(abs(d) < 1e-9 for d, _ in sublayer_params.values()):
            return (model, clip)

        patched = model.clone()
        existing = patched.model_options.get("model_function_wrapper", None)
        patched.model_options["model_function_wrapper"] = _make_wrapper(
            block_index, sublayer_params, txt_strength, img_strength, existing
        )
        return (patched, clip)


NODE_CLASS_MAPPINGS        = {"FluxDoubleBlockLoRA": FluxDoubleBlockLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {"FluxDoubleBlockLoRA": "Flux Double Block LoRA Emulator"}
