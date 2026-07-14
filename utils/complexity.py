"""Small, optional complexity helper for LLFlow inference experiments."""

import torch
import torch.nn as nn


class _LLFlowInferenceWrapper(nn.Module):
    """Expose LLFlow's reverse pass as a single-input module for THOP."""

    def __init__(self, llflow_model):
        super().__init__()
        self.generator = llflow_model.netG
        self._llflow_model = llflow_model
        self._concat_histeq = bool(llflow_model.opt.get('concat_histeq', False))

    def forward(self, lq):
        # THOP receives an RGB dummy image, while LLFlow's test pipeline appends
        # three histogram-equalized channels when this option is enabled. The
        # duplicated values are sufficient here because profiling depends on
        # tensor shapes and executed operators, not image content.
        if self._concat_histeq:
            lq = torch.cat([lq, lq], dim=1)
        z = self._llflow_model.get_z(
            heat=0,
            batch_size=lq.shape[0],
            lr_shape=lq.shape,
        ).to(lq.device)
        output, _ = self.generator(lr=lq, z=z, eps_std=0, reverse=True)
        return output


def measure_llflow_complexity(llflow_model, input_size, device):
    """Measure total parameters and THOP operations for one LLFlow reverse pass.

    Args:
        llflow_model: Initialized ``LLFlowModel`` containing the loaded generator.
        input_size: Input tensor size as ``(channels, height, width)``.
        device: Torch device used for the profiling forward pass.

    Returns:
        A dictionary with parameter count and THOP operations in giga units.

    Raises:
        RuntimeError: If the optional ``thop`` dependency is unavailable.
    """
    try:
        from thop import profile
    except ImportError as exc:
        raise RuntimeError('THOP is required for FLOPs statistics. Install requirements.txt first.') from exc

    generator = llflow_model.netG
    params_m = sum(parameter.numel() for parameter in generator.parameters()) / 1e6
    wrapper = _LLFlowInferenceWrapper(llflow_model).to(device).eval()
    dummy = torch.randn(1, *input_size, device=device)
    with torch.no_grad():
        operations, _ = profile(wrapper, inputs=(dummy,), verbose=False)

    return {
        'params_m': params_m,
        'flops_g': operations / 1e9,
        'input_size': '1x{}x{}x{}'.format(*input_size),
        'complexity_tool': 'thop.profile',
        'complexity_note': 'THOP returned operations / 1e9; no extra 2x MACs conversion.',
    }
