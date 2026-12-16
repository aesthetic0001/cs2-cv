"""Straight-through simulation of the packed detector for fine-tuning."""

import torch
from torch import fx, nn
from torch.nn import functional as F

from .int4_detector import Packed, activation_step, conv_activation
from .model import ConvNormAct


def fake_quantize(values, scale, lower=-8, upper=7):
    # Use the integer epilogue's ties-away rounding rule and the clamp gradient.
    scaled = (values.float() / scale).clamp(lower, upper)
    rounded = scaled.sign() * (scaled.abs() + 0.5).floor()
    return ((scaled + (rounded - scaled).detach()) * scale).to(values.dtype)


class QatGraph(fx.Interpreter):
    def __init__(self, graph, scales, packed):
        super().__init__(graph)
        self.scales = scales
        self.packed = packed
        self.packed.garbage_collect_values = False
        self.convolutions = {}
        self.fused = set()
        for node in graph.graph.nodes:
            if node.op != "call_module":
                continue
            module = self.fetch_attr(node.target)
            if isinstance(module, (nn.Conv2d, ConvNormAct)):
                self.convolutions[node.name] = conv_activation(self, node, module)
                activation, output = self.convolutions[node.name]
                if activation is not None and output != node.name:
                    self.fused.add(output)

    def run_node(self, node):
        self.node = node
        if node.name in self.fused:
            return self.fetch_args_kwargs_from_env(node)[0][0]
        result = super().run_node(node)
        actual = self.packed.env.get(node)
        if not isinstance(actual, Packed) or actual.data.ndim != 4:
            return result
        simulated = result
        scale = self.scales.get(node.name)
        module = self.fetch_attr(node.target) if node.op == "call_module" else None
        if (
            scale is not None and node.name not in self.convolutions
            and not isinstance(module, (nn.MaxPool2d, nn.Dropout2d))
            and node.target is not F.interpolate
        ):
            simulated = fake_quantize(result, scale)
        deployed = actual.codes().permute(0, 3, 1, 2) * actual.scale
        # Keep the real integer forward pass. Backpropagate through the
        # differentiable simulation of each operator.
        return deployed + (simulated - simulated.detach())

    def run(self, images):
        with torch.no_grad(), torch.autocast("cuda", enabled=False):
            self.packed.refresh_weights()
            self.packed.run(images)
        try:
            return super().run(images)
        finally:
            self.packed.env.clear()

    def call_module(self, target, args, kwargs):
        name = self.node.name
        if name not in self.convolutions:
            return super().call_module(target, args, kwargs)
        module = self.fetch_attr(target)
        conv = module.conv if isinstance(module, ConvNormAct) else module
        weights, bias = conv.weight, conv.bias
        if isinstance(module, ConvNormAct):
            bn = module.bn
            affine = bn.weight * (bn.running_var + bn.eps).rsqrt()
            weights = weights * affine[:, None, None, None]
            bias = bn.bias - bn.running_mean * affine
        scale = weights.detach().abs().amax(dim=(1, 2, 3), keepdim=True).clamp_min(1e-8) / 7
        # The exporter uses ties-to-even for weight packing.
        levels = (weights / scale).clamp(-8, 7)
        qweights = (levels + (levels.round() - levels).detach()) * scale
        value = F.conv2d(args[0], qweights, bias, conv.stride, conv.padding, conv.dilation, conv.groups)
        activation, output = self.convolutions[name]
        output_scale = self.scales[output]
        if activation is not None:
            value = activation(fake_quantize(value, activation_step(activation, output_scale), -128, 127))
        return fake_quantize(value, output_scale)
