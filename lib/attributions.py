import copy
import gc

import numpy as np
import quantus
import torch
from captum.attr import Saliency

from lib.helpers import squeeze_channels
from lib.pga import PGA
from lib.surrogates import set_module_standard_backward_, soften_module_inplace_


class GradientAscentDiff:
    def __init__(
        self,
        model,
        squeeze_channel_mode=None,
        **pga_kwargs,
    ):
        self.model = model
        self.atk = PGA(
            self.model,
            **pga_kwargs,
        )
        self.atk.set_mode_targeted_by_label(quiet=True)
        self.squeeze_channel_mode = squeeze_channel_mode

    def attribute(self, inputs, target):
        if isinstance(inputs, np.ndarray):
            device = next(self.model.parameters()).device
            inputs = torch.as_tensor(inputs, device=device)
            target = torch.as_tensor(target, device=device)
        else:
            inputs = inputs.to(self.atk.device)
            target = target.to(self.atk.device)

        adv_inputs = self.atk(inputs, target)

        attributions = (
            adv_inputs - inputs
        )  # if clip_margin is not None, then usually grad != (adv_images - images) due to the clipping!

        if self.squeeze_channel_mode is not None:
            attributions = squeeze_channels(
                attributions,
                mode=self.squeeze_channel_mode,
            )

        return attributions


class PullbackWrapper:
    def __init__(self, func, temperatures=None):
        self.func = func
        self.temperatures = temperatures

    def __call__(self, model, inputs, targets, **kwargs):
        # NOTE: This modifies the model IN PLACE,
        # but should not affect later forward nor backward passes,
        # as we restore standard_backward in the finally block.
        if self.temperatures is not None:
            soften_module_inplace_(
                model,
                temperatures=self.temperatures,
                standard_backward=False,
                # fill_default_temperatures=False,
                fill_default_temperatures=True,
            )
        else:
            set_module_standard_backward_(model, standard_backward=False)

        try:
            return self.func(model, inputs, targets, **kwargs)
        finally:
            set_module_standard_backward_(model, standard_backward=True)


class PullbackAscentDiff(GradientAscentDiff):
    def __init__(
        self,
        model,
        temperatures=None,
        squeeze_channel_mode=None,
        **pga_kwargs,
    ):
        super().__init__(
            model,
            squeeze_channel_mode=squeeze_channel_mode,
            **pga_kwargs,
        )
        self.temperatures = temperatures

    def attribute(self, inputs, target):
        if self.temperatures is not None:
            soften_module_inplace_(
                self.model,
                temperatures=self.temperatures,
                standard_backward=False,
                fill_default_temperatures=False,
            )
        else:
            set_module_standard_backward_(self.model, standard_backward=False)

        try:
            attributions = super().attribute(inputs, target)
        finally:
            # Reset standard backward after pullback attribution call.
            set_module_standard_backward_(self.model, standard_backward=True)

        return attributions


# QUANTUS ADAPTERS
# TODO: PGA assumes images are in [-1,1], so we may need to add normalization here?


def quantus_gradient_ascent_diff_explain_func(
    model,
    inputs,
    targets,
    squeeze_channel_mode=None,
    device=None,
    **pga_kwargs,
):
    """
    Quantus-compatible explain_func for LocalGradientAscent.
    Args:
        model: PyTorch model
        inputs: torch.Tensor or np.ndarray, shape (B, C, H, W)
        targets: torch.Tensor or np.ndarray, shape (B,)
        alpha, steps, eps: hyperparameters for LocalGradientAscent
    Returns:
        attributions: np.ndarray, shape (B, C, H, W)
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        model.to(device)

    inputs = torch.as_tensor(inputs, device=device)
    targets = torch.as_tensor(targets, device=device)

    gad = GradientAscentDiff(
        model,
        squeeze_channel_mode=squeeze_channel_mode,
        **pga_kwargs,
    )
    attributions = gad.attribute(inputs, targets)
    return attributions.detach().cpu().numpy()


def quantus_pullback_ascent_diff_explain_func(
    model,
    inputs,
    targets,
    temperatures=None,
    squeeze_channel_mode=None,
    device=None,
    **pga_kwargs,
):
    """
    Quantus-compatible explain_func for LocalGradientAscent.
    Args:
        model: PyTorch model
        inputs: torch.Tensor or np.ndarray, shape (B, C, H, W)
        targets: torch.Tensor or np.ndarray, shape (B,)
        temperatures: dict[str, float], temperatures for SurrogateModules
        alpha, steps, eps: hyperparameters for LocalGradientAscent
    Returns:
        attributions: np.ndarray, shape (B, C, H, W)
    """
    if device is None:
        device = next(model.parameters()).device
    else:
        model.to(device)

    inputs = torch.as_tensor(inputs, device=device)
    targets = torch.as_tensor(targets, device=device)

    pad = PullbackAscentDiff(
        model,
        temperatures=temperatures,
        squeeze_channel_mode=squeeze_channel_mode,
        **pga_kwargs,
    )
    attributions = pad.attribute(inputs, targets)
    return attributions.detach().cpu().numpy()


def smoothgrad_explainer(
    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.ndarray:
    sg_std = kwargs.get("sg_std", 0.15)
    sg_mean = kwargs.get("sg_mean", 0.0)
    n = kwargs.get("n", 50)
    clip = kwargs.get("clip", False)
    device = kwargs.get("device", None)
    use_pullback = kwargs.get("use_pullback", False)

    model.to(device)
    model.eval()

    if use_pullback:
        set_module_standard_backward_(model, standard_backward=False)

    if not isinstance(inputs, torch.Tensor):
        inputs = torch.Tensor(inputs).to(device)
    if not isinstance(targets, torch.Tensor):
        targets = torch.as_tensor(targets).long().to(device)

    b, c, h, w = inputs.shape

    explanation = torch.zeros((n, b, c, h, w))

    saliency = Saliency(model)

    for i in range(n):
        inputs_noisy = inputs + torch.randn_like(inputs) * sg_std + sg_mean
        if clip:
            inputs_noisy = torch.clamp(inputs_noisy, -1.0, 1.0)

        attrs = saliency.attribute(inputs_noisy, target=targets, abs=abs)

        explanation[i] = attrs.detach().cpu()

    explanation = explanation.mean(dim=0)

    if normalise:
        explanation = quantus.normalise_func.normalise_by_negative(explanation)

    if isinstance(explanation, torch.Tensor):
        return explanation.detach().cpu().numpy()

    if use_pullback:
        set_module_standard_backward_(model, standard_backward=True)

    return explanation


def fusiongrad_explainer(
    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.ndarray:
    std = kwargs.get("std", 0.1)
    mean = kwargs.get("mean", 1.0)
    n = kwargs.get("n", 10)
    m = kwargs.get("m", 10)
    sg_std = kwargs.get("sg_std", 0.15)
    sg_mean = kwargs.get("sg_mean", 0.0)
    posterior_mean = kwargs.get("posterior_mean", None)
    noise_type = kwargs.get("noise_type", "multiplicative")
    clip = kwargs.get("clip", False)
    device = kwargs.get("device", None)
    use_pullback = kwargs.get("use_pullback", False)

    model.to(device)
    model.eval()

    if use_pullback:
        set_module_standard_backward_(model, standard_backward=False)

    original_state = copy.deepcopy(model.state_dict())

    try:
        if not isinstance(inputs, torch.Tensor):
            inputs = torch.Tensor(inputs).to(device)
        else:
            inputs = inputs.to(device)

        if not isinstance(targets, torch.Tensor):
            targets = torch.as_tensor(targets).long().to(device)
        else:
            targets = targets.long().to(device)

        b, c, h, w = inputs.shape

        explanation = torch.zeros((n, m, b, c, h, w))

        if posterior_mean is None:
            posterior_mean = copy.deepcopy(model.state_dict())

        distribution = torch.distributions.normal.Normal(
            loc=torch.as_tensor(mean, dtype=torch.float32, device=device),
            scale=torch.as_tensor(std + 1e-6, dtype=torch.float32, device=device),
        )

        def _sample(
            model, posterior_mean, distribution, std, noise_type="multiplicative"
        ):
            model.load_state_dict(posterior_mean)

            if std != 0.0:
                with torch.no_grad():
                    for param in model.parameters():
                        noise = distribution.sample(param.shape).to(param.device)

                        if noise_type == "additive":
                            param.add_(noise)
                        elif noise_type == "multiplicative":
                            param.mul_(noise)
                        else:
                            raise ValueError(
                                "noise_type must be 'additive' or 'multiplicative'."
                            )

            return model

        for i in range(n):
            model = _sample(
                model=model,
                posterior_mean=posterior_mean,
                distribution=distribution,
                std=std,
                noise_type=noise_type,
            )

            saliency = Saliency(model)

            for j in range(m):
                inputs_noisy = inputs + torch.randn_like(inputs) * sg_std + sg_mean

                if clip:
                    inputs_noisy = torch.clamp(inputs_noisy, -1.0, 1.0)

                attrs = saliency.attribute(inputs_noisy, target=targets, abs=abs)

                explanation[i, j] = attrs.detach().cpu()

        explanation = explanation.mean(dim=(0, 1))

        if normalise:
            explanation = quantus.normalise_func.normalise_by_negative(explanation)

        if isinstance(explanation, torch.Tensor):
            return explanation.detach().cpu().numpy()

        return explanation

    finally:
        model.load_state_dict(original_state)

        if use_pullback:
            set_module_standard_backward_(model, standard_backward=True)

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def compute_gradcam(
    model,
    inputs,
    targets,
    target_layer,
    relu_attributions=True,
    attribute_to_layer_input=False,
):
    """
    4D activation (B, K, h', w').

    Steps:
      1. forward with a hook on target_layer,
      2. y_c = logit of the target class for each sample,
      3. dy_c/dA via torch.autograd.grad (does not touch param.grad),
      4. alpha_k = mean of dy_c/dA_k over (h', w')  -> (B, K, 1, 1),
      5. CAM = sum_k alpha_k * A_k  -> (B, 1, h', w'),
      6. optional ReLU.
    Returns:
        torch.Tensor (B, 1, h', w'), detached.
    """

    stored = {}

    def _hook(module, inp, out):
        if attribute_to_layer_input:
            acts = inp[0]
        else:
            acts = out
        if not isinstance(acts, torch.Tensor):
            raise TypeError(
                "Grad-CAM: target layer must take/return a single tensor, "
                f"got {type(acts)}."
            )
        stored["acts"] = acts
        if not attribute_to_layer_input:
            # Return a copy so that later in-place ops (e.g. ReLU(inplace=True))
            # cannot overwrite the stored activations.
            return out.clone()

    handle = target_layer.register_forward_hook(_hook)
    try:
        with torch.enable_grad():
            # Make sure the graph reaches the layer even if all params are frozen.
            x = inputs.detach().clone().requires_grad_(True)

            logits = model(x)  # (B, num_classes)

            # Samples are independent (model.eval()), so the gradient of the sum
            # w.r.t. A[i] equals dy_c[i]/dA[i] for every sample i.
            scores = logits.gather(1, targets.view(-1, 1)).sum()

            acts = stored["acts"]
            if acts.dim() != 4:
                raise ValueError(
                    f"Grad-CAM expects 4D activations (B, K, h, w), got {tuple(acts.shape)}."
                )

            (grads,) = torch.autograd.grad(scores, acts)  # (B, K, h', w')

        weights = grads.mean(dim=(2, 3), keepdim=True)  # alpha_k: (B, K, 1, 1)
        cam = (weights * acts).sum(dim=1, keepdim=True)  # (B, 1, h', w')

        if relu_attributions:
            cam = torch.relu(cam)

        return cam.detach()

    finally:
        handle.remove()


def _resolve_gradcam_layer(model, layer=None):
    """
    Returns the module Grad-CAM should hook into.
      - layer is None -> the last nn.Conv2d in the model,
      - layer is str  -> resolved via model.get_submodule (e.g. "features.28", "layer4"),
      - layer is nn.Module.
    """
    if layer is None:
        convs = [m for m in model.modules() if isinstance(m, torch.nn.Conv2d)]
        if len(convs) == 0:
            raise ValueError(
                "Grad-CAM: no nn.Conv2d found in the model, pass `layer` explicitly."
            )
        return convs[-1]
    if isinstance(layer, str):
        return model.get_submodule(layer)
    if isinstance(layer, torch.nn.Module):
        return layer
    raise TypeError(f"Grad-CAM: unsupported `layer` type: {type(layer)}")


def gradcam_explainer(
    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.ndarray:
    """
    Quantus-compatible Grad-CAM explain_func, via captum.LayerGradCam.

    kwargs:
        layer: str | nn.Module | None.
        relu_attributions: bool - apply ReLU to the CAM.
        attribute_to_layer_input: bool - use the layer's input instead of its output (default False).
        upsample: bool - upsample the CAM to the input's (H, W) (default True).
        interpolate_mode: str - "bilinear" | "nearest".
        repeat_channels: bool - return (B, C, H, W) instead of (B, 1, H, W) (default False).
        device: torch device.
        use_pullback: bool - use surrogate (pullback) backward, as in the other explainers.
    Returns:
        np.ndarray of shape (B, 1, H, W), or (B, C, H, W) if repeat_channels=True.
    """
    layer = kwargs.get("layer", None)
    relu_attributions = kwargs.get("relu_attributions", True)
    attribute_to_layer_input = kwargs.get("attribute_to_layer_input", False)
    upsample = kwargs.get("upsample", True)
    interpolate_mode = kwargs.get("interpolate_mode", "bilinear")
    repeat_channels = kwargs.get("repeat_channels", False)
    device = kwargs.get("device", None)
    use_pullback = kwargs.get("use_pullback", False)

    if device is None:
        device = next(model.parameters()).device

    model.to(device)
    model.eval()

    inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    targets = torch.as_tensor(targets, device=device).long()

    b, c, h, w = inputs.shape

    target_layer = _resolve_gradcam_layer(model, layer)

    if use_pullback:
        set_module_standard_backward_(model, standard_backward=False)

    try:
        gradcam = LayerGradCam(model, target_layer)
        attrs = gradcam.attribute(
            inputs,
            target=targets,
            relu_attributions=relu_attributions,
            attribute_to_layer_input=attribute_to_layer_input,
        )  # (B, 1, h', w')

        if upsample and attrs.shape[-2:] != (h, w):
            attrs = LayerAttribution.interpolate(
                attrs, (h, w), interpolate_mode=interpolate_mode
            )

        if repeat_channels:
            attrs = attrs.expand(-1, c, -1, -1)

        if abs:
            attrs = attrs.abs()

        explanation = attrs.detach().cpu().numpy().astype(np.float32)

        if normalise:
            explanation = quantus.normalise_func.normalise_by_negative(explanation)

        return explanation

    finally:
        if use_pullback:
            set_module_standard_backward_(model, standard_backward=True)



class _GuidedReLUFunction(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x.clamp(min=0)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        return grad_output.clamp(min=0) * (x > 0).to(grad_output.dtype)


def _guided_relu_forward(x):
    return _GuidedReLUFunction.apply(x)


def compute_guided_backprop(model, inputs, targets):
    
    patched = []
    for module in model.modules():
        if isinstance(module, torch.nn.ReLU):
            patched.append((module, module.__dict__.get("forward", None)))
            module.forward = _guided_relu_forward  # instance attribute shadows the class method

    try:
        with torch.enable_grad():
            x = inputs.detach().clone().requires_grad_(True)
            logits = model(x)
            scores = logits.gather(1, targets.view(-1, 1)).sum()
            (grads,) = torch.autograd.grad(scores, x)  # (B, C, H, W)
        return grads.detach()

    finally:
        for module, original_forward in patched:
            if original_forward is None:
                del module.forward  # back to nn.ReLU.forward
            else:
                module.forward = original_forward


def guided_backprop_explainer(
    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.ndarray:
    
    backend = kwargs.get("backend", "native")
    device = kwargs.get("device", None)
    use_pullback = kwargs.get("use_pullback", False)

    if device is None:
        device = next(model.parameters()).device

    model.to(device)
    model.eval()

    inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    targets = torch.as_tensor(targets, device=device).long()

    if use_pullback:
        set_module_standard_backward_(model, standard_backward=False)

    try:
        if backend == "native":
            attrs = compute_guided_backprop(model, inputs, targets)  # (B, C, H, W)
        elif backend == "captum":
            attrs = GuidedBackprop(model).attribute(inputs, target=targets)
        else:
            raise ValueError("backend must be 'native' or 'captum'.")

        if abs:
            attrs = attrs.abs()

        explanation = attrs.detach().cpu().numpy().astype(np.float32)

        if normalise:
            explanation = quantus.normalise_func.normalise_by_negative(explanation)

        return explanation

    finally:
        if use_pullback:
            set_module_standard_backward_(model, standard_backward=True)


##PERTURBATIONS
def _model_scores(model, x, targets, use_softmax):
    """Target-class score for each row of x: logit (default) or softmax probability."""
    out = model(x)
    if use_softmax:
        out = torch.softmax(out, dim=1)
    return out.gather(1, targets.view(-1, 1)).squeeze(1)


def compute_occlusion(
    model,
    inputs,
    targets,
    window=(8, 8),
    stride=(4, 4),
    baseline=0.0,
    use_softmax=False,
    batch_size=256,
):
    

    b, c, h, w = inputs.shape
    kh, kw = window
    sh, sw = stride
    if kh > h or kw > w:
        raise ValueError(f"Occlusion window {window} larger than input {(h, w)}.")

    tops = list(range(0, h - kh + 1, sh))
    lefts = list(range(0, w - kw + 1, sw))
    positions = [(t, l) for t in tops for l in lefts]

    # how many windows go into one forward: chunk * B <= batch_size
    chunk = max(1, batch_size // b)

    attr_sum = torch.zeros(b, 1, h, w, device=inputs.device)
    counts = torch.zeros(1, 1, h, w, device=inputs.device)

    with torch.no_grad():
        base_scores = _model_scores(model, inputs, targets, use_softmax)  # (B,)

        for start in range(0, len(positions), chunk):
            pos_chunk = positions[start : start + chunk]
            p = len(pos_chunk)

            occluded = inputs.unsqueeze(0).repeat(p, 1, 1, 1, 1)  # (P, B, C, H, W)
            for i, (t, l) in enumerate(pos_chunk):
                occluded[i, :, :, t : t + kh, l : l + kw] = baseline

            scores = _model_scores(
                model,
                occluded.view(p * b, c, h, w),
                targets.repeat(p),
                use_softmax,
            ).view(p, b)  # (P, B)
            deltas = base_scores.unsqueeze(0) - scores  # (P, B)

            for i, (t, l) in enumerate(pos_chunk):
                attr_sum[:, 0, t : t + kh, l : l + kw] += deltas[i].view(b, 1, 1)
                counts[:, 0, t : t + kh, l : l + kw] += 1

    return attr_sum / counts.clamp(min=1)


def occlusion_explainer(
    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.ndarray:
    """
    Quantus-compatible Occlusion

    kwargs:
        backend: "native" (compute_occlusion, default) | "captum" (captum.Occlusion).
        window: (h, w) occluding patch size, default (8, 8).
        stride: (h, w) step, default (4, 4).
        baseline: float value put into the patch, default 0.
        use_softmax: bool - (default False = logits).
        batch_size: default 256.
        repeat_channels: bool - default False.
        device: torch device.
    Returns:
        np.ndarray of shape (B, 1, H, W), or (B, C, H, W) if repeat_channels=True.
    """
    backend = kwargs.get("backend", "native")
    window = tuple(kwargs.get("window", (8, 8)))
    stride = tuple(kwargs.get("stride", (4, 4)))
    baseline = kwargs.get("baseline", 0.0)
    use_softmax = kwargs.get("use_softmax", False)
    batch_size = kwargs.get("batch_size", 256)
    repeat_channels = kwargs.get("repeat_channels", False)
    device = kwargs.get("device", None)

    if device is None:
        device = next(model.parameters()).device

    model.to(device)
    model.eval()

    inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    targets = torch.as_tensor(targets, device=device).long()

    b, c, h, w = inputs.shape

    if backend == "native":
        attrs = compute_occlusion(
            model,
            inputs,
            targets,
            window=window,
            stride=stride,
            baseline=baseline,
            use_softmax=use_softmax,
            batch_size=batch_size,
        )  # (B, 1, H, W)
    elif backend == "captum":
        attrs = Occlusion(model).attribute(
            inputs,
            sliding_window_shapes=(c, *window),
            strides=(c, *stride),
            baselines=baseline,
            target=targets,
        )[:, :1]  # identical over channels -> (B, 1, H, W)
    else:
        raise ValueError("backend must be 'native' or 'captum'.")

    if repeat_channels:
        attrs = attrs.expand(-1, c, -1, -1)

    if abs:
        attrs = attrs.abs()

    explanation = attrs.detach().cpu().numpy().astype(np.float32)

    if normalise:
        explanation = quantus.normalise_func.normalise_by_negative(explanation)

    return explanation


def sample_rise_grids(n_masks, input_size, s=7, p1=0.5, generator=None, device="cpu"):
    """
    Random part of RISE masks (cheap: N x s x s)
    """

    h, w = input_size
    cell_h, cell_w = int(np.ceil(h / s)), int(np.ceil(w / s))
    grids = (
        torch.rand(n_masks, 1, s, s, generator=generator, device=device) < p1
    ).float()
    dy = torch.randint(0, cell_h, (n_masks,), generator=generator, device=device)
    dx = torch.randint(0, cell_w, (n_masks,), generator=generator, device=device)
    return grids, dy, dx


def upsample_rise_masks(grids, dy, dx, input_size):
    """
      1. bilinear upsampling of the s x s grid to (s + 1) * cell_size
         (cell_size = ceil(H / s)),
      2. crop H x W shifted by (dy, dx) -> smooth masks not aligned to the grid.
    Returns: (n, 1, H, W) with values in [0, 1].
    """

    h, w = input_size
    s = grids.shape[-1]
    cell_h, cell_w = int(np.ceil(h / s)), int(np.ceil(w / s))
    up = torch.nn.functional.interpolate(
        grids, size=((s + 1) * cell_h, (s + 1) * cell_w), mode="bilinear", align_corners=False
    )
    masks = torch.empty(grids.shape[0], 1, h, w, device=grids.device)
    for i in range(grids.shape[0]):
        masks[i] = up[i, :, dy[i] : dy[i] + h, dx[i] : dx[i] + w]
    return masks


def compute_rise(
    model,
    inputs,
    targets,
    n_masks=4000,
    s=7,
    p1=0.5,
    baseline=0.0,
    use_softmax=True,
    batch_size=256,
    seed=None,
):
    """
    RISE from scratch:
        S_c(x) = 1 / (N * p1) * sum_i  P_c(x * M_i + baseline * (1 - M_i)) * M_i
    i.e. the class score-weighted average of random masks. The same N masks are
    used for every image in the batch. (only the s x s grids are kept in memory).
    Returns: (B, 1, H, W).
    """

    b, c, h, w = inputs.shape
    device = inputs.device

    generator = torch.Generator(device=device)
    if seed is not None:
        generator.manual_seed(seed)
    else:
        generator.seed()

    grids, dy, dx = sample_rise_grids(
        n_masks, (h, w), s=s, p1=p1, generator=generator, device=device
    )

    chunk = max(1, batch_size // b)  # masks per forward: chunk * B <= batch_size
    saliency = torch.zeros(b, h, w, device=device)

    with torch.no_grad():
        for start in range(0, n_masks, chunk):
            sl = slice(start, start + chunk)
            masks = upsample_rise_masks(grids[sl], dy[sl], dx[sl], (h, w))  # (n, 1, H, W)
            n = masks.shape[0]

            masked = inputs.unsqueeze(0) * masks.unsqueeze(1) + baseline * (
                1.0 - masks.unsqueeze(1)
            )  # (n, B, C, H, W)

            scores = _model_scores(
                model,
                masked.view(n * b, c, h, w),
                targets.repeat(n),
                use_softmax,
            ).view(n, b)  # (n, B)

            saliency += torch.einsum("nb,nhw->bhw", scores, masks[:, 0])

    saliency = saliency / (n_masks * p1)
    return saliency.unsqueeze(1)  # (B, 1, H, W)


def rise_explainer(
    model, inputs, targets, abs=False, normalise=False, *args, **kwargs
) -> np.ndarray:
    """
    Quantus-compatible RISE.

    kwargs:
        n_masks: int - number of random masks N, default 4000.
        s: int - grid size of the low-resolution masks, default 7.
        p1: float - probability of keeping a grid cell, default 0.5.
        baseline: float - value for masked-out pixels, default 0.0.
        use_softmax: bool - weight masks by softmax probability (default True)
                     or by raw logits.
        batch_size: int - default 256.
        seed: int | None - for reproducible masks (default None = random each call).
        repeat_channels: bool - default False.
        device: torch device.
    Returns:
        np.ndarray of shape (B, 1, H, W), or (B, C, H, W) if repeat_channels=True.
    """
    n_masks = kwargs.get("n_masks", 4000)
    s = kwargs.get("s", 7)
    p1 = kwargs.get("p1", 0.5)
    baseline = kwargs.get("baseline", 0.0)
    use_softmax = kwargs.get("use_softmax", True)
    batch_size = kwargs.get("batch_size", 256)
    seed = kwargs.get("seed", None)
    repeat_channels = kwargs.get("repeat_channels", False)
    device = kwargs.get("device", None)

    if device is None:
        device = next(model.parameters()).device

    model.to(device)
    model.eval()

    inputs = torch.as_tensor(inputs, dtype=torch.float32, device=device)
    targets = torch.as_tensor(targets, device=device).long()

    b, c, h, w = inputs.shape

    attrs = compute_rise(
        model,
        inputs,
        targets,
        n_masks=n_masks,
        s=s,
        p1=p1,
        baseline=baseline,
        use_softmax=use_softmax,
        batch_size=batch_size,
        seed=seed,
    )  # (B, 1, H, W)

    if repeat_channels:
        attrs = attrs.expand(-1, c, -1, -1)

    if abs:
        attrs = attrs.abs()

    explanation = attrs.detach().cpu().numpy().astype(np.float32)

    if normalise:
        explanation = quantus.normalise_func.normalise_by_negative(explanation)

    return explanation
