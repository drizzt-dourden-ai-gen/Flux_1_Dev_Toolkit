# comfyui/custom_nodes/flux_D13-D18_block.py
# D-block control for D13-D18 (Late Semantic / Fine Detail)

def _make_patch(strength_txt, strength_img):
    def patch(args, extra_options):
        ob = extra_options['original_block']
        if abs(strength_txt) < 1e-6 and abs(strength_img) < 1e-6:
            return ob(args)
        a = dict(args)
        if abs(strength_txt) > 1e-6 and 'txt' in a:
            a['txt'] = a['txt'] * (1.0 + strength_txt)
        if abs(strength_img) > 1e-6 and 'img' in a:
            a['img'] = a['img'] * (1.0 + strength_img)
        return ob(a)
    return patch

def _make_wrapper(block_patches, existing=None):
    def wrapper(apply_fn, args):
        c = args['c']
        to = dict(c.get('transformer_options', {}))
        pr = dict(to.get('patches_replace', {}))
        dit = dict(pr.get('dit', {}))
        for idx, fn in block_patches:
            dit[('double_block', idx)] = fn
        pr['dit'] = dit
        to['patches_replace'] = pr
        args['c'] = dict(c)
        args['c']['transformer_options'] = to
        if existing is not None:
            return existing(apply_fn, args)
        return apply_fn(args['input'], args['timestep'], **args['c'])
    return wrapper

class FluxD13D18Block:
    """Controls D13-D18 (Late Semantic / Fine Detail)."""

    @classmethod
    def INPUT_TYPES(cls):
        sl = {'default': 0.0, 'min': -0.02, 'max': 0.02, 'step': 0.001, 'display': 'slider'}
        req = {'model': ('MODEL',), 'clip': ('CLIP',)}
        for i in [13, 14, 15, 16, 17, 18]:
            req[f'{prefix}{i}_txt'] = ('FLOAT', sl)
            req[f'{prefix}{i}_img'] = ('FLOAT', sl)
        return {'required': req}

    RETURN_TYPES = ('MODEL', 'CLIP')
    RETURN_NAMES = ('model', 'clip')
    FUNCTION     = 'apply'
    CATEGORY     = 'flux/d_blocks'

    def apply(self, model, clip, **kwargs):
        patches = []
        for i in [13, 14, 15, 16, 17, 18]:
            t = kwargs.get(f'D{i}_txt', 0.0)
            g = kwargs.get(f'D{i}_img', 0.0)
            if abs(t) > 1e-6 or abs(g) > 1e-6:
                patches.append((i, _make_patch(t, g)))
        if not patches:
            return (model, clip)
        m = model.clone()
        ex = m.model_options.get('model_function_wrapper', None)
        m.model_options['model_function_wrapper'] = _make_wrapper(patches, ex)
        return (m, clip)

NODE_CLASS_MAPPINGS = {"FluxD13D18Block": FluxD13D18Block}
NODE_DISPLAY_NAME_MAPPINGS = {"FluxD13D18Block": "Flux D‑Block Control (D13-D18)"}
