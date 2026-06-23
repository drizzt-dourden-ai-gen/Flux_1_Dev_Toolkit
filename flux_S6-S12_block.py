# comfyui/custom_nodes/flux_S6-S12_block.py
# S-block control for S6-S12 (Mid-Level Detail)

def _make_patch(img_strength):
    def patch(args, extra_options):
        ob = extra_options['original_block']
        if abs(img_strength) < 1e-6:
            return ob(args)
        a = dict(args)
        if 'img' in a:
            a['img'] = a['img'] * (1.0 + img_strength)
        return ob(a)
    return patch

def _make_wrapper(block_patches, existing=None):
    def wrapper(apply_fn, args):
        c = args['c']
        to = dict(c.get('transformer_options', {}))
        pr = dict(to.get('patches_replace', {}))
        dit = dict(pr.get('dit', {}))
        for idx, fn in block_patches:
            dit[('single_block', idx)] = fn
        pr['dit'] = dit
        to['patches_replace'] = pr
        args['c'] = dict(c)
        args['c']['transformer_options'] = to
        if existing is not None:
            return existing(apply_fn, args)
        return apply_fn(args['input'], args['timestep'], **args['c'])
    return wrapper

class FluxS6S12Block:
    """Controls S6-S12 (Mid-Level Detail)."""

    @classmethod
    def INPUT_TYPES(cls):
        sl = {'default': 0.0, 'min': -0.02, 'max': 0.02, 'step': 0.001, 'display': 'slider'}
        req = {'model': ('MODEL',), 'clip': ('CLIP',)}
        for i in [6, 7, 8, 9, 10, 11, 12]:
            req[f'{prefix}{i}_img'] = ('FLOAT', sl)
        return {'required': req}

    RETURN_TYPES = ('MODEL', 'CLIP')
    RETURN_NAMES = ('model', 'clip')
    FUNCTION     = 'apply'
    CATEGORY     = 'flux/s_blocks'

    def apply(self, model, clip, **kwargs):
        patches = []
        for i in [6, 7, 8, 9, 10, 11, 12]:
            g = kwargs.get(f'S{i}_img', 0.0)
            if abs(g) > 1e-6:
                patches.append((i, _make_patch(g)))
        if not patches:
            return (model, clip)
        m = model.clone()
        ex = m.model_options.get('model_function_wrapper', None)
        m.model_options['model_function_wrapper'] = _make_wrapper(patches, ex)
        return (m, clip)

NODE_CLASS_MAPPINGS = {"FluxS6S12Block": FluxS6S12Block}
NODE_DISPLAY_NAME_MAPPINGS = {"FluxS6S12Block": "Flux S‑Block Control (S6-S12)"}
