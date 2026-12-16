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
