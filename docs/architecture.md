# Detector architecture

The detector finds visible players in Counter-Strike 2 replay footage. It predicts an approximate full-body box and the player's absolute CT or T side. A replay's point-of-view team can be used downstream to interpret teammate or opponent.

## Image to predictions

1. Resize RGB footage to 960 × 540 and pad the bottom to 960 × 544. Normalize each RGB channel.
2. Extract maps from an ImageNet-pretrained CSPNeXt-Tiny backbone at strides 4, 8, 16, and 32. Project each map to 96 channels. Refine P2 and P3 with independent residual CSP layers before fusion.
3. At each stride, add the projected local map and three contributions from the other strides. Each path has independent 1 × 1 → SiLU → 1 × 1 channel mixing. Fine-to-coarse paths average-pool before mixing. Coarse-to-fine paths use nearest-neighbour upsampling after mixing.
4. Refine the fused stride-4 map with one residual CSP block before prediction. Each level has an independent CT/T classifier and a depthwise box head. The four-scale grid provides 43,350 candidate locations per frame.
5. Decode anchor-free center offsets and positive box dimensions in stride units. Rank candidates by their highest sigmoid CT/T score, apply class-agnostic NMS at IoU 0.60, then return boxes in source-video coordinates.

![Released detector architecture from input to detections](detector-architecture.png)

*Figure 1. The detector fuses four feature scales and adds one residual CSP block to P2 before prediction. Panel (b) shows the order of resizing and channel mixing for each direction.*

[Vector PDF](detector-architecture.pdf) · [Model code](../cs2_detector/model.py)

### Nearest-neighbour upsampling

The coarse-to-fine path applies its channel mixer on the smaller grid, then copies each mixed feature vector to the nearest locations on the finer grid. With an integer scale factor of 2, each coarse cell becomes a 2 × 2 block of identical values. Here is one channel of a 2× example.

```text
Coarse map      Upsampled map
A B             A A B B
C D      →      A A B B
                C C D D
                C C D D
```

On the P5 → P2 path, the 30 × 17 stride-32 map is upsampled 8× in each dimension to match the 240 × 136 stride-4 map. Each coarse cell's entire 96-channel vector is copied to an 8 × 8 block. The operation has no learned weights and creates no fine-scale detail. The destination map supplies that detail when the contributions are added elementwise.

The mixer uses only pointwise operations, so mixing before replication produces the same result as mixing afterward, up to numerical precision. For P5 → P2, doing it before replication means evaluating the mixer at 510 locations instead of 32,640.

[`F.interpolate(..., mode="nearest")` in the fusion path](../cs2_detector/model.py#L330)

## Training objective

Assign up to three eligible locations per player using box-center distance and a preferred stride based on box size. Use sigmoid focal loss for classification and twice the GIoU loss for box regression. Divide both terms by the number of positive cells in the batch, clamped to one. Global frame shuffling preserves a diverse mix of clips through the end of the pass.

[Assignment and loss implementation](../cs2_detector/loss.py) · [Global shuffling implementation](../cs2_detector/global_shuffle.py)
