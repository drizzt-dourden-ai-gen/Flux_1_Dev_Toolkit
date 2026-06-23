# comfyui/custom_nodes/flux_single_block_lora.py
# Per-sublayer LoRA emulator for Flux single stream blocks (S0–S37)

from __future__ import annotations
import torch
import contextlib


_SINGLE_SUBLAYERS = [
    "linear1",
    "linear2",
    "modulation_lin",
]

_ATTR_MAP = {
    "linear1":        ("linear1",    None),
    "linear2":        ("linear2",    None),
    "modulation_lin": ("modulation", "lin"),
}


def _resolve(block, parent_attr, child):
    parent = getattr(block, parent_attr, None)
    if parent is None:
        return None
    if child is None:
        return parent
    if isinstance(child, int):
        try:
            return parent[child]
        except Exception:
            return None
    return getattr(parent, child, None)


@contextlib.contextmanager
def _temporary_patch(block, sublayer_params, strength):
    hooks = []
    for key, (delta, alpha) in sublayer_params.items():
        if abs(delta) < 1e-9:
            continue
        parent_attr, child = _ATTR_MAP[key]
        linear = _resolve(block, parent_attr, child)
        if linear is None:
            continue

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


def _make_block_patch(sublayer_params, strength):
    def patch(args, extra_options):
        original_block = extra_options["original_block"]
        block = None
        try:
            for cell in original_block.__closure__ or []:
                try:
                    obj = cell.cell_contents
                    if hasattr(obj, "linear1") and hasattr(obj, "linear2"):
                        block = obj
                        break
                except ValueError:
                    continue
        except Exception:
            pass

        if block is None:
            return original_block(args)

        with _temporary_patch(block, sublayer_params, strength):
            return original_block(args)

    return patch


def _make_wrapper(block_index, sublayer_params, strength, existing_wrapper=None):
    def wrapper(apply_model_fn, args):
        c = args["c"]
        to = c.get("transformer_options", {})

        patches_replace = dict(to.get("patches_replace", {}))
        dit = dict(patches_replace.get("dit", {}))
        dit[("single_block", block_index)] = _make_block_patch(sublayer_params, strength)
        patches_replace["dit"] = dit
        to = dict(to)
        to["patches_replace"] = patches_replace
        args["c"] = dict(c)
        args["c"]["transformer_options"] = to

        if existing_wrapper is not None:
            return existing_wrapper(apply_model_fn, args)
        return apply_model_fn(args["input"], args["timestep"], **args["c"])

    return wrapper


class FluxSingleBlockLoRA:
    @classmethod
    def INPUT_TYPES(cls):
        s_delta    = {"default": 0.0, "min": -0.1, "max": 0.1,  "step": 0.001, "display": "slider"}
        s_alpha    = {"default": 1.0, "min":  0.9, "max": 1.1,  "step": 0.001,   "display": "slider"}
        s_strength = {"default": 1.0, "min":  0.9, "max": 1.1,  "step": 0.001,   "display": "slider"}

        required = {
            "model":       ("MODEL",),
            "clip":        ("CLIP",),
            "block_index": ("INT",   {"default": 0, "min": 0, "max": 37, "step": 1}),
            "strength":    ("FLOAT", s_strength),
        }
        optional = {}
        for key in _SINGLE_SUBLAYERS:
            optional[f"{key}_delta"] = ("FLOAT", s_delta)
            optional[f"{key}_alpha"] = ("FLOAT", s_alpha)

        return {"required": required, "optional": optional}

    RETURN_TYPES = ("MODEL", "CLIP")
    RETURN_NAMES = ("model", "clip")
    FUNCTION     = "apply"
    CATEGORY     = "flux/lora_emulator"

    def apply(self, model, clip, block_index, strength, **kwargs):
        sublayer_params = {
            key: (kwargs.get(f"{key}_delta", 0.0),
                  kwargs.get(f"{key}_alpha", 1.0))
            for key in _SINGLE_SUBLAYERS
        }

        if all(abs(d) < 1e-9 for d, _ in sublayer_params.values()):
            return (model, clip)

        patched = model.clone()
        existing = patched.model_options.get("model_function_wrapper", None)
        patched.model_options["model_function_wrapper"] = _make_wrapper(
            block_index, sublayer_params, strength, existing
        )
        return (patched, clip)


NODE_CLASS_MAPPINGS        = {"FluxSingleBlockLoRA": FluxSingleBlockLoRA}
NODE_DISPLAY_NAME_MAPPINGS = {"FluxSingleBlockLoRA": "Flux Single Block LoRA Emulator"}
