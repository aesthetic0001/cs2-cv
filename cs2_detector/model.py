import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

STRIDES = (8, 16, 32)
HEAD_TYPES = ("linear", "mlp", "cls-mlp", "cls-mlp-box-dw", "objectness")
CHECKPOINT_URL = (
    "https://download.openmmlab.com/mmdetection/v3.0/rtmdet/"
    "cspnext_rsb_pretrain/cspnext-tiny_imagenet_600e.pth"
)


class ConvNormAct(nn.Module):
    def __init__(self, inputs, outputs, kernel=1, stride=1, groups=1):
        super().__init__()
        self.conv = nn.Conv2d(
            inputs, outputs, kernel, stride, kernel // 2, groups=groups, bias=False
        )
        self.bn = nn.BatchNorm2d(outputs, eps=1e-3, momentum=0.03)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x):
        return self.act(self.bn(self.conv(x)))


class DepthwiseConv(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.depthwise_conv = ConvNormAct(channels, channels, 5, groups=channels)
        self.pointwise_conv = ConvNormAct(channels, channels)

    def forward(self, x):
        return self.pointwise_conv(self.depthwise_conv(x))


class CSPBlock(nn.Module):
    def __init__(self, channels, residual):
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels, 3)
        self.conv2 = DepthwiseConv(channels)
        self.residual = residual

    def forward(self, x):
        out = self.conv2(self.conv1(x))
        return x + out if self.residual else out


class ChannelAttention(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.fc = nn.Conv2d(channels, channels, 1)

    def forward(self, x):
        weights = self.fc(x.mean(dim=(2, 3), keepdim=True))
        return x * F.hardsigmoid(weights)


class CSPLayer(nn.Module):
    def __init__(self, channels, residual, depth=1):
        super().__init__()
        hidden = channels // 2
        self.main_conv = ConvNormAct(channels, hidden)
        self.short_conv = ConvNormAct(channels, hidden)
        self.blocks = nn.Sequential(*(CSPBlock(hidden, residual) for _ in range(depth)))
        self.attention = ChannelAttention(channels)
        self.final_conv = ConvNormAct(channels, channels)

    def forward(self, x):
        branches = torch.cat((self.blocks(self.main_conv(x)), self.short_conv(x)), dim=1)
        return self.final_conv(self.attention(branches))


class SpatialPyramidPooling(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = ConvNormAct(channels, channels // 2)
        self.conv2 = ConvNormAct(channels * 2, channels)
        self.pools = nn.ModuleList(nn.MaxPool2d(k, 1, k // 2) for k in (5, 9, 13))

    def forward(self, x):
        x = self.conv1(x)
        return self.conv2(torch.cat((x, *(pool(x) for pool in self.pools)), dim=1))


class CSPNeXtTiny(nn.Module):
    """P5 backbone with module names matching the OpenMMLab checkpoint."""

    def __init__(self, stride4=False):
        super().__init__()
        self.stride4 = stride4
        self.channels = (48, 96, 192, 384) if stride4 else (96, 192, 384)
        self.stem = nn.Sequential(
            ConvNormAct(3, 12, 3, 2), ConvNormAct(12, 12, 3), ConvNormAct(12, 24, 3)
        )
        self.stage1 = nn.Sequential(ConvNormAct(24, 48, 3, 2), CSPLayer(48, True))
        self.stage2 = nn.Sequential(ConvNormAct(48, 96, 3, 2), CSPLayer(96, True))
        self.stage3 = nn.Sequential(ConvNormAct(96, 192, 3, 2), CSPLayer(192, True))
        self.stage4 = nn.Sequential(
            ConvNormAct(192, 384, 3, 2), SpatialPyramidPooling(384), CSPLayer(384, False)
        )

    def load_pretrained(self, path: Path):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        weights = {
            key.removeprefix("backbone."): value
            for key, value in checkpoint["state_dict"].items()
            if key.startswith("backbone.")
        }
        self.load_state_dict(weights, strict=True)

    def forward(self, images, return_stem=False):
        stem = self.stem(images)
        p2 = self.stage1(stem)
        p3 = self.stage2(p2)
        p4 = self.stage3(p3)
        features = (p3, p4, self.stage4(p4))
        features = (p2, *features) if self.stride4 else features
        return (stem, features) if return_stem else features


class StrideTwoHead(nn.Module):
    """One-way fusion from P2 and P3 into a 48-channel P1 head."""
    def __init__(self, neck_width, shared_classifier=False, depth=1, post_depth=0):
        super().__init__()
        self.project = nn.Sequential(ConvNormAct(24, 48), CSPLayer(48, residual=True))
        self.mixers = nn.ModuleList(
            nn.Sequential(nn.Conv2d(neck_width, 48, 1), nn.SiLU(), nn.Conv2d(48, 48, 1))
            for _ in range(2)
        )
        self.classifier = nn.Sequential(nn.Conv2d(48, 48, 1), nn.SiLU(), nn.Conv2d(48, 2, 1))
        self.regressor = nn.Sequential(nn.Conv2d(48, 48, 3, padding=1, groups=48),
                                       nn.SiLU(), nn.Conv2d(48, 4, 1))
        nn.init.constant_(self.classifier[-1].bias, math.log(0.01 / 0.99))
        nn.init.zeros_(self.regressor[-1].weight)
        with torch.no_grad():
            self.regressor[-1].bias.copy_(torch.tensor([0., 0., 1.5, 3.]))
        if shared_classifier:
            # Preserve the original initialization order for the P1 regression branch.
            self.classifier = nn.Conv2d(48, neck_width, 1)
        # Append after initializing the heads so common weights match at a fixed seed.
        for _ in range(depth - 1):
            block = CSPBlock(24, residual=True)
            nn.init.zeros_(block.conv2.pointwise_conv.bn.weight)
            self.project[1].blocks.append(block)
        self.post_fusion = None
        if post_depth:
            self.post_fusion = CSPLayer(48, residual=True, depth=post_depth)
            nn.init.zeros_(self.post_fusion.final_conv.bn.weight)

    def forward(self, inputs):
        stem, p2, p3 = inputs
        x = self.project(stem)
        for mix, source in zip(self.mixers, (p2, p3)):
            x = x + F.interpolate(mix(source), size=x.shape[-2:], mode="nearest")
        if self.post_fusion is not None:
            x = x + self.post_fusion(x)
        return self.classifier(x), self.regressor(x)


class Detector(nn.Module):
    def __init__(self, neck_width=96, dropout=0.0, head_type="linear", stride4=False,
                 learned_downsampling=False, prepool=False, extra_csp=False, detail_branch="none",
                 shared_classifier=False, p1_depth=1, p1_post_depth=0, p2_post_csp=False,
                 p2_post_depth=None):
        super().__init__()
        if head_type not in HEAD_TYPES:
            raise ValueError(f"Unknown head type: {head_type}")
        self.head_type = head_type
        self.shared_classifier = shared_classifier
        if detail_branch not in ("none", "stride1", "stride2"):
            raise ValueError(f"Unknown detail branch: {detail_branch}")
        if detail_branch != "none" and not stride4:
            raise ValueError("Both detail branches require stride 4")
        if detail_branch == "stride2" and head_type != "cls-mlp-box-dw":
            raise ValueError("The stride-2 branch requires cls-mlp-box-dw heads")
        self.detail_branch = detail_branch
        if p1_depth < 1 or (p1_depth != 1 and detail_branch != "stride2"):
            raise ValueError("A custom P1 depth requires the stride-2 branch and a positive block count")
        self.p1_depth = p1_depth
        if p1_post_depth < 0 or (p1_post_depth and detail_branch != "stride2"):
            raise ValueError("P1 post-fusion depth must be nonnegative and requires the stride-2 branch")
        self.p1_post_depth = p1_post_depth
        self.strides = (4, *STRIDES) if stride4 else STRIDES
        self.backbone = CSPNeXtTiny(stride4=stride4)
        self.lateral = nn.ModuleList(
            ConvNormAct(channels, neck_width) for channels in self.backbone.channels
        )
        # A 1x1 convolution implements the same linear map at every grid point.
        self.fusion = nn.ModuleDict({
            f"{src}_{dst}": nn.Sequential(
                nn.Conv2d(neck_width, neck_width, 1),
                nn.SiLU(inplace=True),
                nn.Conv2d(neck_width, neck_width, 1),
            )
            for src in range(len(self.strides)) for dst in range(len(self.strides)) if src != dst
        })
        self.dropout = nn.Dropout2d(dropout)
        self.classification = nn.ModuleList(nn.Conv2d(neck_width, 2, 1) for _ in self.strides)
        self.regression = nn.ModuleList(nn.Conv2d(neck_width, 4, 1) for _ in self.strides)
        for classifier, regressor in zip(self.classification, self.regression):
            nn.init.constant_(classifier.bias, math.log(0.01 / 0.99))
            nn.init.zeros_(regressor.weight)
            with torch.no_grad():
                regressor.bias.copy_(torch.tensor([0.0, 0.0, 1.5, 3.0]))
        # Initialize the output projections identically across all head variants.
        if head_type in ("mlp", "cls-mlp", "cls-mlp-box-dw", "objectness"):
            self.classification = self._mlp_heads(self.classification, neck_width)
        if head_type == "mlp":
            self.regression = self._mlp_heads(self.regression, neck_width)
        elif head_type in ("cls-mlp-box-dw", "objectness"):
            self.regression = nn.ModuleList(
                nn.Sequential(
                    nn.Conv2d(neck_width, neck_width, 3, padding=1, groups=neck_width),
                    nn.SiLU(),
                    projection,
                )
                for projection in self.regression
            )
        self.objectness = nn.ModuleList()
        if head_type == "objectness":
            projections = [nn.Conv2d(neck_width, 1, 1) for _ in self.strides]
            for projection, team in zip(projections, self.classification):
                nn.init.constant_(projection.bias, math.log(0.01 / 0.99))
                nn.init.zeros_(team[-1].bias)
            self.objectness = self._mlp_heads(projections, neck_width)

        # Create these last so a fixed seed gives identical shared weights.
        self.downsample = nn.ModuleDict()
        if learned_downsampling:
            for src, source_stride in enumerate(self.strides):
                for dst in range(src + 1, len(self.strides)):
                    factor = self.strides[dst] // source_stride
                    # Match the footprint, alignment and initial output of AvgPool.
                    conv = nn.Conv2d(neck_width, neck_width, factor, stride=factor,
                                     groups=neck_width, bias=False)
                    nn.init.constant_(conv.weight, 1.0 / (factor * factor))
                    self.downsample[f"{src}_{dst}"] = conv
        self.prepool = nn.ModuleList()
        if prepool:
            for _ in self.strides[:-1]:
                conv = nn.Conv2d(neck_width, neck_width, 3, padding=1, groups=neck_width, bias=False)
                nn.init.dirac_(conv.weight, groups=neck_width)
                self.prepool.append(conv)
        self.refinement = nn.ModuleDict()
        if extra_csp:
            for stride in self.strides:
                if stride <= 8:
                    layer = CSPLayer(neck_width, residual=True, depth=2)
                    # Zero the residual branch initially, preserving projected features.
                    nn.init.zeros_(layer.final_conv.bn.weight)
                    self.refinement[str(stride)] = layer
        self.fusion_strides = self.strides
        self.detail = None
        if detail_branch == "stride1":
            self.detail = nn.Sequential(
                ConvNormAct(3, 16, 3), ConvNormAct(16, 16, 3, groups=16),
                ConvNormAct(16, 24, 3, 2), ConvNormAct(24, 24, 3, groups=24),
                ConvNormAct(24, 48, 3, 2), nn.Conv2d(48, neck_width, 1, bias=False),
            )
            nn.init.zeros_(self.detail[-1].weight)
        elif detail_branch == "stride2":
            self.detail = StrideTwoHead(neck_width, shared_classifier, p1_depth, p1_post_depth)
            self.strides = (2, *self.strides)
        if shared_classifier:
            # Register a single parameter set, called once per prediction level.
            self.classification = nn.ModuleList([self.classification[0]])
        self.p2_post_fusion = None
        if p2_post_depth is None:
            p2_post_depth = int(p2_post_csp)
        if p2_post_depth < 0 or (p2_post_csp and p2_post_depth == 0):
            raise ValueError("Invalid P2 post-fusion depth")
        self.p2_post_depth = p2_post_depth
        if p2_post_depth:
            if not stride4:
                raise ValueError("P2 post-fusion refinement requires stride 4")
            self.p2_post_fusion = CSPLayer(neck_width, residual=True, depth=1)
            nn.init.zeros_(self.p2_post_fusion.final_conv.bn.weight)
            # Append last so shared projections and attention retain the one-block initialization.
            for _ in range(p2_post_depth - 1):
                self.p2_post_fusion.blocks.append(CSPBlock(neck_width // 2, residual=True))

    @staticmethod
    def _mlp_heads(projections, width):
        return nn.ModuleList(
            nn.Sequential(nn.Conv2d(width, width, 1), nn.SiLU(), projection)
            for projection in projections
        )

    def forward(self, images):
        if self.detail_branch == "stride2":
            stem, maps = self.backbone(images, return_stem=True)
        else:
            maps = self.backbone(images)
        features = tuple(layer(feature) for layer, feature in zip(self.lateral, maps))
        if self.detail_branch == "stride1":
            features = (features[0] + self.detail(images), *features[1:])
        if self.refinement:
            features = tuple(
                feature + self.refinement[str(stride)](feature) if str(stride) in self.refinement else feature
                for stride, feature in zip(self.fusion_strides, features)
            )
        # Reuse each filtered map across all of its fine-to-coarse paths.
        fine = tuple(layer(features[i]) for i, layer in enumerate(self.prepool)) if self.prepool else features
        logits, offsets = [], []
        if self.detail_branch == "stride2":
            scores, boxes = self.detail((stem, features[0], features[1]))
            if self.shared_classifier:
                scores = self.classification[0](scores)
            logits.append(scores.flatten(2).transpose(1, 2))
            offsets.append(boxes.flatten(2).transpose(1, 2))
        for dst, base in enumerate(features):
            fused = base
            for src, feature in enumerate(features):
                if src == dst:
                    continue
                path = f"{src}_{dst}"
                mix = self.fusion[path]
                if src < dst:
                    source = fine[src]
                    if self.downsample:
                        reduced = self.downsample[path](source)
                    else:
                        reduced = F.avg_pool2d(source, self.fusion_strides[dst] // self.fusion_strides[src])
                    contribution = mix(reduced)
                else:
                    # Pointwise mixing commutes with nearest-neighbor upsampling.
                    contribution = F.interpolate(mix(feature), size=base.shape[-2:], mode="nearest")
                fused = fused + contribution
            if self.fusion_strides[dst] == 4 and self.p2_post_fusion is not None:
                fused = fused + self.p2_post_fusion(fused)
            fused = self.dropout(fused)
            scores = self.classification[0 if self.shared_classifier else dst](fused)
            if self.objectness:
                # Output order is player logit, conditional CT logit, conditional T logit.
                scores = torch.cat((self.objectness[dst](fused), scores), dim=1)
            logits.append(scores.flatten(2).transpose(1, 2))
            offsets.append(self.regression[dst](fused).flatten(2).transpose(1, 2))
        return torch.cat(logits, dim=1), torch.cat(offsets, dim=1)


def make_grid(height, width, device, levels=STRIDES):
    centers, strides = [], []
    for stride in levels:
        y, x = torch.meshgrid(
            torch.arange(height // stride, device=device),
            torch.arange(width // stride, device=device),
            indexing="ij",
        )
        centers.append((torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5) * stride)
        strides.append(torch.full((x.numel(),), stride, device=device))
    return torch.cat(centers), torch.cat(strides)


def decode_offsets(offsets, centers, strides):
    offsets = offsets.float()
    box_centers = centers + offsets[..., :2] * strides[:, None]
    half_size = (F.softplus(offsets[..., 2:]) + 1e-4) * (strides[:, None] / 2)
    return torch.cat((box_centers - half_size, box_centers + half_size), dim=-1)


def clip_boxes(boxes, width, height):
    return torch.stack((
        boxes[..., 0].clamp(0, width), boxes[..., 1].clamp(0, height),
        boxes[..., 2].clamp(0, width), boxes[..., 3].clamp(0, height),
    ), dim=-1)


@torch.no_grad()
def detections(logits, offsets, grid, width, height, score_threshold=0.25, max_boxes=100):
    from torchvision.ops import batched_nms

    centers, strides = grid
    if logits.shape[-1] == 3:
        scores = logits[..., 0].float().sigmoid()
        labels = logits[..., 1:].argmax(dim=-1)
    else:
        scores, labels = logits.float().sigmoid().max(dim=-1)
    eligible = (scores >= score_threshold) & (centers[:, 0] < width) & (centers[:, 1] < height)
    scores, indices = scores.masked_fill(~eligible, -1).topk(min(1000, scores.numel()))
    selected = scores >= score_threshold
    scores, indices = scores[selected], indices[selected]
    boxes = clip_boxes(decode_offsets(offsets[indices], centers[indices], strides[indices]), width, height)
    labels = labels[indices]
    valid = (boxes[:, 2:] > boxes[:, :2]).all(dim=-1)
    boxes, scores, labels = boxes[valid], scores[valid], labels[valid]
    # The predicted box is class agnostic. Suppress duplicates regardless of CT/T score.
    keep = batched_nms(boxes, scores, torch.zeros_like(labels), 0.6)[:max_boxes]
    return boxes[keep], scores[keep], labels[keep]
