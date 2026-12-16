import torch
from torch.nn import functional as F

from .data import DEFAULT_SIZE, IGNORE
from .model import decode_offsets


BALANCED_TOPK = {f"top{k}-balanced": k for k in (1, 3, 5, 9, 15)}
ASSIGNMENTS = ("top3", "preferred-inside", "all-inside", "center-weighted", "center-per-player",
               *BALANCED_TOPK)


def intersection(boxes, targets):
    top_left = torch.maximum(boxes[..., :2], targets[..., :2])
    bottom_right = torch.minimum(boxes[..., 2:], targets[..., 2:])
    return (bottom_right - top_left).clamp_min(0).prod(dim=-1)


def giou_loss(boxes, targets):
    intersect = intersection(boxes, targets)
    union = (
        (boxes[..., 2:] - boxes[..., :2]).prod(dim=-1)
        + (targets[..., 2:] - targets[..., :2]).prod(dim=-1)
        - intersect
    )
    enclosing = (
        torch.maximum(boxes[..., 2:], targets[..., 2:])
        - torch.minimum(boxes[..., :2], targets[..., :2])
    ).prod(dim=-1)
    return 1 - intersect / union.clamp_min(1e-6) + (
        enclosing - union
    ) / enclosing.clamp_min(1e-6)


def assign(targets, centers, strides, image_size=DEFAULT_SIZE, *, assignment="top3"):
    return _assign(targets, centers, strides, image_size, assignment)[:4]


@torch.no_grad()
def _assign(targets, centers, strides, image_size, assignment):
    if assignment not in ASSIGNMENTS:
        raise ValueError(f"Unknown assignment: {assignment}")
    width, height = image_size
    boxes, labels = targets[..., :4], targets[..., 4].long()
    target_centers = (boxes[..., :2] + boxes[..., 2:]) / 2
    distance = ((target_centers[:, :, None] - centers) / strides[None, :, None]).square().sum(-1)
    inside = ((centers >= boxes[:, :, None, :2]) & (centers < boxes[:, :, None, 2:])).all(-1)
    valid = (centers[:, 0] < width) & (centers[:, 1] < height)

    size = (boxes[..., 2:] - boxes[..., :2]).prod(dim=-1).sqrt()
    preferred = torch.where(size < 64, 8, torch.where(size < 128, 16, 32))
    finest = strides[0]
    preferred = torch.where(size < 32, finest.clamp_min(4), preferred)
    preferred = torch.where(size < 24, finest, preferred)
    allowed = (labels[:, :, None] >= 0) & inside & valid
    fallback_stride = finest
    if assignment in ("preferred-inside", "center-weighted", "center-per-player"):
        fallback_stride = preferred[..., None]
        allowed &= strides == fallback_stride
    penalty = (strides.log2() - preferred[:, :, None].log2()).abs() * 10
    cost = (distance + penalty).masked_fill(~allowed, torch.inf)
    # Tiny boxes can fall between grid centers. Signed center offsets make the
    # closest location on the fallback grid a valid regression target in this case.
    fallback_cost, fallback = distance.masked_fill((strides != fallback_stride) | ~valid, torch.inf).min(-1)
    use_fallback = (labels >= 0) & ~allowed.any(dim=-1)
    k = 3 if assignment == "top3" else BALANCED_TOPK.get(assignment)
    if k is None:
        # All eligible cells compete. Keep the existing cost for overlapping players.
        matches = cost.scatter_reduce_(
            2, fallback.unsqueeze(-1),
            fallback_cost.masked_fill(~use_fallback, torch.inf).unsqueeze(-1), reduce="amin"
        )
    else:
        best, locations = cost.topk(min(k, cost.shape[-1]), dim=-1, largest=False)
        locations[..., 0] = torch.where(use_fallback, fallback, locations[..., 0])
        best[..., 0] = torch.where(use_fallback, fallback_cost, best[..., 0])
        matches = cost.fill_(torch.inf).scatter_reduce_(2, locations, best, reduce="amin")
    best_cost, owners = matches.min(dim=1)
    positive = best_cost.isfinite()
    ignored = (inside & (labels[:, :, None] == IGNORE)).any(dim=1)
    include = valid & (~ignored | positive)
    boxes = boxes.gather(1, owners[..., None].expand(-1, -1, 4))
    labels = labels.gather(1, owners)
    return boxes, labels, positive, include, owners


def player_weights(owners, positive, num_targets):
    """Split three positives' worth of weight equally among each player's assigned cells."""
    counts = owners.new_zeros((owners.shape[0], num_targets))
    counts.scatter_add_(1, owners, positive.long())
    weights = 3.0 / counts.gather(1, owners).clamp_min(1).float()
    return weights.masked_fill(~positive, 0), (3 * (counts > 0).sum()).clamp_min(1)


@torch.no_grad()
def center_weights(centers, boxes, owners, positive, num_targets):
    """Gaussian weights with mean one over each player's assigned grid locations."""
    size = (boxes[..., 2:] - boxes[..., :2]).clamp_min(1e-6)
    delta = centers - (boxes[..., 2:] + boxes[..., :2]) / 2
    # Sigma is one quarter of each side. Avoid underflow for off-grid fallback cells.
    distance = (4 * delta / size).square().sum(-1).clamp_max(32)
    weights = (-0.5 * distance).exp().masked_fill(~positive, 0)
    sums = weights.new_zeros((owners.shape[0], num_targets))
    sums.scatter_add_(1, owners, weights)
    counts = torch.zeros_like(sums).scatter_add_(1, owners, positive.float())
    return weights * (counts / sums.clamp_min(1e-12)).gather(1, owners)


def loss(logits, offsets, targets, grid, image_size=DEFAULT_SIZE, *, assignment="top3"):
    centers, strides = grid
    boxes, labels, positive, include, owners = _assign(targets, centers, strides, image_size, assignment)
    positive_count = positive.sum().clamp_min(1)
    box_weights = positive
    if assignment in BALANCED_TOPK or assignment in ("all-inside", "center-per-player"):
        box_weights, positive_count = player_weights(owners, positive, targets.shape[1])
        if assignment == "center-per-player":
            # Per-player mean-one Gaussian times 3/N gives a total weight of three.
            box_weights *= center_weights(centers, boxes, owners, positive, targets.shape[1])
    elif assignment == "center-weighted":
        box_weights = center_weights(centers, boxes, owners, positive, targets.shape[1])
    if assignment in BALANCED_TOPK or assignment in ("all-inside", "center-weighted", "center-per-player"):
        # Background cells retain unit weight before normalization.
        include = torch.where(positive, box_weights, include.float())
    logits = logits.float()
    if logits.shape[-1] == 3:
        # Only assigned players supervise the conditional team distribution.
        team_targets = labels.masked_fill(~positive, -100)
        team = F.cross_entropy(logits[..., 1:].reshape(-1, 2), team_targets.flatten(), reduction="none")
        team = (team.reshape_as(positive) * box_weights).sum()
        logits = logits[..., :1]
        truth = positive[..., None].float()
    else:
        team = 0.0
        classes = torch.arange(2, device=logits.device)
        truth = ((labels[..., None] == classes) & positive[..., None]).float()
    prob = logits.sigmoid()
    probability_correct = torch.where(truth.bool(), prob, 1 - prob)
    alpha = torch.where(truth.bool(), 0.25, 0.75)
    focal = F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    focal = (alpha * (1 - probability_correct).square() * focal * include[..., None]).sum()
    # GIoU uses full precision for distant players that occupy only a few pixels.
    regression = giou_loss(decode_offsets(offsets, centers, strides), boxes)
    return (focal + 0.25 * team) / positive_count, (regression * box_weights).sum() / positive_count
