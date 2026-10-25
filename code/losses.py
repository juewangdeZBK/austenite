



import torch
import torch.nn as nn
import torch.nn.functional as F


def to_gray01(x):
    




    if x.min() < 0:
        x = (x + 1.0) / 2.0
    x = x.clamp(0, 1)

    if x.size(1) == 1:
        gray = x
    else:
        r = x[:, 0:1]
        g = x[:, 1:2]
        b = x[:, 2:3]
        gray = 0.299 * r + 0.587 * g + 0.114 * b
    return gray


def build_input_guidance(
    x,
    threshold=0.35,
    gain=2.5,
    gamma=2.0,
    blur=5,
    neg_ratio=0.25
):
    








    gray = to_gray01(x)           # [B,1,H,W] in [0,1]
    darkness = 1.0 - gray         

    
    prior = ((darkness - threshold) / max(1e-6, 1.0 - threshold)).clamp(0, 1)
    prior = prior.pow(gamma)

    if blur is not None and blur > 1:
        if blur % 2 == 0:
            blur += 1
        prior = F.avg_pool2d(prior, kernel_size=blur, stride=1, padding=blur // 2)

    pixel_weight = 1.0 + gain * prior
    pos_weight = 1.0 + gain * prior
    neg_weight = 1.0 + gain * neg_ratio * prior  

    return prior, pixel_weight, pos_weight, neg_weight


class WeightedDiceLoss(nn.Module):
    def __init__(self, smooth=1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target, weight=None):
        if weight is None:
            weight = torch.ones_like(target)

        pred = pred.contiguous().view(pred.size(0), -1)
        target = target.contiguous().view(target.size(0), -1)
        weight = weight.contiguous().view(weight.size(0), -1)

        intersection = (weight * pred * target).sum(dim=1)
        denom = (weight * pred).sum(dim=1) + (weight * target).sum(dim=1)

        dice = (2.0 * intersection + self.smooth) / (denom + self.smooth)
        return 1.0 - dice.mean()


class WeightedL1Loss(nn.Module):
    def forward(self, pred, target, weight=None):
        if weight is None:
            weight = torch.ones_like(target)
        loss = weight * torch.abs(pred - target)
        return loss.sum() / weight.sum().clamp_min(1e-8)


class FocalBCELoss(nn.Module):
    def __init__(self, alpha=0.9, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred, target, pos_weight=None, neg_weight=None):
        pred = pred.clamp(1e-7, 1 - 1e-7)

        if pos_weight is None:
            pos_weight = torch.ones_like(target)
        if neg_weight is None:
            neg_weight = torch.ones_like(target)

        loss_pos = -self.alpha * pos_weight * ((1 - pred) ** self.gamma) * target * torch.log(pred)
        loss_neg = -(1 - self.alpha) * neg_weight * (pred ** self.gamma) * (1 - target) * torch.log(1 - pred)

        loss = loss_pos + loss_neg

        norm = (target * pos_weight + (1 - target) * neg_weight).sum().clamp_min(1e-8)
        return loss.sum() / norm


# ===== soft-clDice =====
def soft_erode(img):
    p1 = -F.max_pool2d(-img, kernel_size=(3, 1), stride=1, padding=(1, 0))
    p2 = -F.max_pool2d(-img, kernel_size=(1, 3), stride=1, padding=(0, 1))
    return torch.min(p1, p2)


def soft_dilate(img):
    return F.max_pool2d(img, kernel_size=3, stride=1, padding=1)


def soft_open(img):
    return soft_dilate(soft_erode(img))


def soft_skel(img, iters=10):
    img = img.clamp(0, 1)
    skel = F.relu(img - soft_open(img))
    for _ in range(iters):
        img = soft_erode(img)
        delta = F.relu(img - soft_open(img))
        skel = skel + F.relu(delta - skel * delta)
    return skel


class SoftClDiceLoss(nn.Module):
    def __init__(self, iters=10, smooth=1.0):
        super().__init__()
        self.iters = iters
        self.smooth = smooth

    def forward(self, pred, target):
        skel_pred = soft_skel(pred, self.iters)
        skel_true = soft_skel(target, self.iters)

        tprec = (skel_pred * target).sum(dim=(1, 2, 3)) + self.smooth
        tprec = tprec / (skel_pred.sum(dim=(1, 2, 3)) + self.smooth)

        tsens = (skel_true * pred).sum(dim=(1, 2, 3)) + self.smooth
        tsens = tsens / (skel_true.sum(dim=(1, 2, 3)) + self.smooth)

        cldice = 1.0 - (2.0 * tprec * tsens) / (tprec + tsens + self.smooth)
        return cldice.mean()


class BoundaryGANLoss(nn.Module):
    




    def __init__(
        self,
        w_bce=1.0,
        w_dice=1.0,
        w_l1=5.0,
        w_cldice=0.3,
        alpha=0.9,
        gamma=2.0,
        use_input_guide=True,
        input_guide_gain=2.5,
        input_guide_threshold=0.35,
        input_guide_gamma=2.0,
        input_guide_blur=5,
        input_guide_neg_ratio=0.25
    ):
        super().__init__()
        self.bce = FocalBCELoss(alpha=alpha, gamma=gamma)
        self.dice = WeightedDiceLoss()
        self.l1 = WeightedL1Loss()
        self.cldice = SoftClDiceLoss(iters=10, smooth=1.0)

        self.w_bce = w_bce
        self.w_dice = w_dice
        self.w_l1 = w_l1
        self.w_cldice = w_cldice

        self.use_input_guide = use_input_guide
        self.input_guide_gain = input_guide_gain
        self.input_guide_threshold = input_guide_threshold
        self.input_guide_gamma = input_guide_gamma
        self.input_guide_blur = input_guide_blur
        self.input_guide_neg_ratio = input_guide_neg_ratio

    def forward(self, pred, target, x=None):
        




        if self.use_input_guide and x is not None:
            prior, pixel_weight, pos_weight, neg_weight = build_input_guidance(
                x,
                threshold=self.input_guide_threshold,
                gain=self.input_guide_gain,
                gamma=self.input_guide_gamma,
                blur=self.input_guide_blur,
                neg_ratio=self.input_guide_neg_ratio
            )
        else:
            prior = torch.zeros_like(target)
            pixel_weight = torch.ones_like(target)
            pos_weight = torch.ones_like(target)
            neg_weight = torch.ones_like(target)

        loss_bce = self.bce(pred, target, pos_weight=pos_weight, neg_weight=neg_weight)
        loss_dice = self.dice(pred, target, weight=pixel_weight)
        loss_l1 = self.l1(pred, target, weight=pixel_weight)
        loss_cldice = self.cldice(pred, target)

        total = (
            self.w_bce * loss_bce +
            self.w_dice * loss_dice +
            self.w_l1 * loss_l1 +
            self.w_cldice * loss_cldice
        )

        return total, {
            'bce': loss_bce.item(),
            'dice': loss_dice.item(),
            'l1': loss_l1.item(),
            'cldice': loss_cldice.item(),
            'prior_mean': prior.mean().item()
        }