"""Experimental detector with packed INT4 activations between operators."""

from dataclasses import dataclass
import operator

import torch
from torch import fx, nn
from torch.nn import functional as F

from .int4_native import NativeInt4, pack, pack_weights, unpack
from .model import ConvNormAct, Detector

SHIFT = 24
UNIT = 1 << SHIFT
PACKED_FORMAT = "cs2-detector-w4a4-v1"


class DetectorTracer(fx.Tracer):
    def is_leaf_module(self, module, name):
        return isinstance(module, ConvNormAct) or super().is_leaf_module(module, name)


class Calibration(fx.Interpreter):
    """Collect bounded samples from each tensor in the floating-point graph."""

    def __init__(self, graph):
        super().__init__(graph)
        self.samples = {}

    def run_node(self, node):
        value = super().run_node(node)
        if isinstance(value, torch.Tensor) and value.ndim == 4:
            flat = value.reshape(-1)
            step = max(1, flat.numel() // 1024)
            self.samples.setdefault(node.name, []).append(flat[::step][:1024].clone())
        return value

    def scales(self):
        scales = {}
        for name, samples in self.samples.items():
            values = torch.cat(samples)
            magnitudes = values.abs()
            ranges = torch.quantile(
                magnitudes, values.new_tensor([0.95, 0.98, 0.99, 0.995, 0.999, 1.0])
            ).clamp_min(1e-6)
            candidates = ranges[:, None] / 7
            reconstructed = (values / candidates).round().clamp(-8, 7) * candidates
            mse = (values - reconstructed).square().mean(dim=1)
            scales[name] = candidates[mse.argmin(), 0].item()
        return scales


def trace_detector(model):
    return fx.GraphModule(model, DetectorTracer().trace(model))


def calibrate_scales(graph, calibration_images):
    calibration = Calibration(graph)
    for images in calibration_images:
        calibration.run(images)
    return calibration.scales()


@dataclass(frozen=True)
class Packed:
    data: torch.Tensor
    channels: int
    scale: float

    @classmethod
    def from_codes(cls, values, scale):
        return cls(pack(values.clamp(-8, 7)), values.shape[-1], scale)

    @property
    def shape(self):
        n, h, w, _ = self.data.shape
        return n, self.channels, h, w

    def codes(self):
        return unpack(self.data, self.channels).int()


def fixed_point(values):
    rounded = (values.abs() + UNIT // 2) >> SHIFT
    return torch.where(values < 0, -rounded, rounded)


def ratio(source, target, divisor=1):
    return round(UNIT * source / (target * divisor))


def conv_activation(interpreter, node, module):
    if isinstance(module, ConvNormAct):
        return F.silu, node.name
    if len(node.users) == 1:
        user = next(iter(node.users))
        if user.op == "call_module" and isinstance(interpreter.fetch_attr(user.target), nn.SiLU):
            return F.silu, user.name
        if user.op == "call_function" and user.target is F.hardsigmoid:
            return F.hardsigmoid, user.name
    return None, node.name


def activation_step(activation, output_scale):
    # SiLU is effectively linear in the positive tail and near zero in the
    # negative tail. Extra table resolution limits input-rounding error.
    return 3 / 128 if activation is F.hardsigmoid else max(output_scale / 8, 0.05)


class PackedDetector(fx.Interpreter):
    """Run the detector's FX graph with integer kernels and boundary Q/DQ."""

    @classmethod
    @torch.inference_mode()
    def calibrate(cls, model, calibration_images, library):
        parameter = next(model.parameters())
        if model.training or not parameter.is_cuda or parameter.dtype != torch.float32:
            raise ValueError("Calibration requires a CUDA FP32 detector in eval mode")
        graph = trace_detector(model)
        return cls(graph, calibrate_scales(graph, calibration_images), library)

    def __init__(self, graph, scales, library):
        super().__init__(graph)
        self.scales = scales
        self.native = NativeInt4(library)
        self.kernels = {}
        self.fused = set()
        self.refresh_weights()

    def refresh_weights(self):
        for node in self.graph.nodes:
            if node.op != "call_module":
                continue
            module = self.fetch_attr(node.target)
            if isinstance(module, (nn.Conv2d, ConvNormAct)):
                self.prepare_conv(node, module)

    def packed_state(self):
        kernels = {}
        for name, (parameters, output_scale, channels, input_scale) in self.kernels.items():
            kernels[name] = {
                "parameters": {
                    key: value.cpu() if isinstance(value, torch.Tensor) else value
                    for key, value in parameters.items()
                },
                "output_scale": output_scale,
                "channels": channels,
                "input_scale": input_scale,
            }
        return {
            "format": PACKED_FORMAT, "scales": self.scales, "fused": sorted(self.fused),
            "kernels": kernels,
        }

    @classmethod
    def from_packed_state(cls, state, library, device="cuda"):
        if state.get("format") != PACKED_FORMAT:
            raise ValueError("Unsupported packed detector format")
        # The topology supplies pooling and shape operations. All convolution
        # parameters come from the artifact, with no floating checkpoint needed.
        with torch.device("meta"):
            graph = trace_detector(Detector().eval())
        detector = cls.__new__(cls)
        fx.Interpreter.__init__(detector, graph)
        detector.native = NativeInt4(library)
        detector.scales = state["scales"]
        detector.fused = set(state["fused"])
        detector.kernels = {
            name: (
                {key: value.to(device) if isinstance(value, torch.Tensor) else value
                 for key, value in kernel["parameters"].items()},
                kernel["output_scale"], kernel["channels"], kernel["input_scale"],
            )
            for name, kernel in state["kernels"].items()
        }
        return detector

    @torch.no_grad()
    def prepare_conv(self, node, module):
        activation, name = conv_activation(self, node, module)
        if name != node.name:
            self.fused.add(name)
        conv = (
            nn.utils.fusion.fuse_conv_bn_eval(module.conv, module.bn)
            if isinstance(module, ConvNormAct) else module
        )
        if (
            conv.kernel_size[0] != conv.kernel_size[1] or conv.padding[0] != conv.padding[1]
            or conv.stride[0] != conv.stride[1] or conv.dilation != (1, 1)
            or conv.padding_mode != "zeros"
        ):
            raise ValueError(f"Unsupported convolution at {node.name}")

        weights = conv.weight.detach()
        weight_scale = weights.abs().amax(dim=(1, 2, 3)).clamp_min(1e-8) / 7
        codes = (weights / weight_scale[:, None, None, None]).round().clamp(-8, 7)
        bias = conv.bias if conv.bias is not None else torch.zeros_like(weight_scale)
        output_scale = self.scales[name]
        table = None
        if activation is not None:
            table_step = activation_step(activation, output_scale)
            bucket = torch.arange(-128, 128, device=weights.device) * table_step
            table = (activation(bucket) / output_scale).round().clamp(-8, 7).to(torch.uint8) & 15
        unit_scale = table_step if table is not None else output_scale

        input_node = node.args[0]
        # Dropout and interpolation preserve the packed scale of their input.
        while (
            input_node.op == "call_module" and isinstance(self.fetch_attr(input_node.target), nn.Dropout2d)
            or input_node.op == "call_function" and input_node.target is F.interpolate
        ):
            input_node = input_node.args[0]
        input_scale = self.scales[input_node.name]

        self.kernels[node.name] = dict(
            weights=pack_weights(codes),
            inputs=conv.in_channels,
            kernel=conv.kernel_size[0],
            stride=conv.stride[0],
            padding=conv.padding[0],
            groups=conv.groups,
            multipliers=(weight_scale * (UNIT * input_scale / unit_scale)).round().int(),
            biases=(bias * (UNIT / unit_scale)).round().long(),
            table=table,
        ), output_scale, conv.out_channels, input_scale

    @torch.inference_mode()
    def __call__(self, images):
        if not images.is_cuda or not images.is_floating_point():
            raise ValueError("Expected CUDA floating-point NCHW images")
        packed_outputs = self.run(images)
        outputs = []
        for levels in packed_outputs:
            codes = torch.cat([level.data for level in levels], dim=1)
            scales = torch.cat([
                torch.full((level.data.shape[1], 1), level.scale, device=codes.device, dtype=torch.float32)
                for level in levels
            ])
            outputs.append(unpack(codes, levels[0].channels).float() * scales)
        return tuple(outputs)

    def run_node(self, node):
        self.node = node
        return super().run_node(node)

    def placeholder(self, target, args, kwargs):
        images = super().placeholder(target, args, kwargs)
        scale = self.scales[self.node.name]
        return Packed.from_codes((images.permute(0, 2, 3, 1) / scale).round(), scale)

    def call_module(self, target, args, kwargs):
        source, = args
        name = self.node.name
        if name in self.kernels:
            parameters, scale, channels, input_scale = self.kernels[name]
            if source.scale != input_scale:
                raise ValueError(f"Packed scale mismatch at {name}")
            return Packed(self.native.conv(source.data, **parameters), channels, scale)
        module = self.fetch_attr(target)
        if name in self.fused or isinstance(module, nn.Dropout2d):
            return source
        if isinstance(module, nn.MaxPool2d):
            padding, kernel = module.padding, module.kernel_size
            values = F.pad(source.codes(), (0, 0, padding, padding, padding, padding), value=-8)
            maxima = values.unfold(1, kernel, 1).unfold(2, kernel, 1).amax(dim=(-1, -2))
            return Packed.from_codes(maxima, source.scale)
        raise ValueError(f"Unsupported packed module at {name}")

    def call_method(self, target, args, kwargs):
        value, *params = args
        if target == "mean" and kwargs == {"dim": (2, 3), "keepdim": True}:
            height, width = value.data.shape[1:3]
            scale = self.scales[self.node.name]
            total = value.codes().sum(dim=(1, 2), keepdim=True)
            return Packed.from_codes(fixed_point(total * ratio(value.scale, scale, height * width)), scale)
        if target == "flatten" and params == [2]:
            return Packed(value.data.flatten(1, 2), value.channels, value.scale)
        if target == "transpose" and params == [1, 2]:
            # The packed channel axis is already last.
            return value
        raise ValueError(f"Unsupported packed method at {self.node.name}")

    def call_function(self, target, args, kwargs):
        name = self.node.name
        if target in (getattr, operator.getitem):
            return target(*args, **kwargs)
        if name in self.fused:
            return args[0]
        if target in (operator.add, operator.mul):
            first, second = args
            scale = self.scales[name]
            if target is operator.add:
                values = (
                    first.codes().long() * ratio(first.scale, scale)
                    + second.codes().long() * ratio(second.scale, scale)
                )
            else:
                values = first.codes().long() * second.codes() * ratio(first.scale * second.scale, scale)
            return Packed.from_codes(fixed_point(values), scale)
        if target is torch.cat and kwargs.get("dim") == 1:
            parts, = args
            if parts[0].data.ndim == 3:
                # Keep each output level's scale until the final dequantization.
                return parts
            scale = self.scales[name]
            codes = torch.cat([
                fixed_point(part.codes().long() * ratio(part.scale, scale))
                if part.scale != scale else part.codes() for part in parts
            ], dim=-1)
            return Packed.from_codes(codes, scale)
        if target is F.interpolate and kwargs.get("mode") == "nearest":
            source, = args
            height, width = kwargs["size"]
            y, x = source.data.shape[1:3]
            rows = torch.arange(height, device=source.data.device) * y // height
            columns = torch.arange(width, device=source.data.device) * x // width
            resized = source.data[:, rows[:, None], columns[None, :]].contiguous()
            return Packed(resized, source.channels, source.scale)
        if target is F.avg_pool2d:
            source, factor = args
            scale = self.scales[name]
            _, height, width, _ = source.data.shape
            height, width = height // factor, width // factor
            cropped = source.codes()[:, :height * factor, :width * factor]
            totals = cropped.reshape(-1, height, factor, width, factor, source.channels).sum(dim=(2, 4))
            return Packed.from_codes(fixed_point(totals * ratio(source.scale, scale, factor**2)), scale)
        raise ValueError(f"Unsupported packed function at {name}")
