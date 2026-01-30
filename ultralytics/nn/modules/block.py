# Ultralytics YOLO 🚀, AGPL-3.0 license
"""Block modules."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultralytics.utils.torch_utils import fuse_conv_and_bn

from .conv import Conv, DWConv, GhostConv, LightConv, RepConv, autopad
from .transformer import TransformerBlock

__all__ = (
    "DFL",
    "HGBlock",
    "HGStem",
    "SPP",
    "SPPF",
    "C1",
    "C2",
    "C3",
    "C2f",
    "C2fAttn",
    "ImagePoolingAttn",
    "ContrastiveHead",
    "BNContrastiveHead",
    "C3x",
    "C3TR",
    "C3Ghost",
    "GhostBottleneck",
    "Bottleneck",
    "BottleneckCSP",
    "Proto",
    "RepC3",
    "ResNetLayer",
    "RepNCSPELAN4",
    "ELAN1",
    "ADown",
    "AConv",
    "SPPELAN",
    "CBFuse",
    "CBLinear",
    "C3k2",
    "C2fPSA",
    "C2PSA",
    "RepVGGDW",
    "CIB",
    "C2fCIB",
    "Attention",
    "PSA",
    "SCDown",
    "HAB",
    "DMFTv3",
    "StableMergeBlock",
    "ASFFmobile",
    "DMFTv4",
)


class DFL(nn.Module):
    """
    Integral module of Distribution Focal Loss (DFL).

    Proposed in Generalized Focal Loss https://ieeexplore.ieee.org/document/9792391
    """

    def __init__(self, c1=16):
        """Initialize a convolutional layer with a given number of input channels."""
        super().__init__()
        self.conv = nn.Conv2d(c1, 1, 1, bias=False).requires_grad_(False)
        x = torch.arange(c1, dtype=torch.float)
        self.conv.weight.data[:] = nn.Parameter(x.view(1, c1, 1, 1))
        self.c1 = c1

    def forward(self, x):
        """Applies a transformer layer on input tensor 'x' and returns a tensor."""
        b, _, a = x.shape  # batch, channels, anchors
        return self.conv(x.view(b, 4, self.c1, a).transpose(2, 1).softmax(1)).view(b, 4, a)
        # return self.conv(x.view(b, self.c1, 4, a).softmax(1)).view(b, 4, a)


class Proto(nn.Module):
    """YOLOv8 mask Proto module for segmentation models."""

    def __init__(self, c1, c_=256, c2=32):
        """
        Initializes the YOLOv8 mask Proto module with specified number of protos and masks.

        Input arguments are ch_in, number of protos, number of masks.
        """
        super().__init__()
        self.cv1 = Conv(c1, c_, k=3)
        self.upsample = nn.ConvTranspose2d(c_, c_, 2, 2, 0, bias=True)  # nn.Upsample(scale_factor=2, mode='nearest')
        self.cv2 = Conv(c_, c_, k=3)
        self.cv3 = Conv(c_, c2)

    def forward(self, x):
        """Performs a forward pass through layers using an upsampled input image."""
        return self.cv3(self.cv2(self.upsample(self.cv1(x))))


class HGStem(nn.Module):
    """
    StemBlock of PPHGNetV2 with 5 convolutions and one maxpool2d.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2):
        """Initialize the SPP layer with input/output channels and specified kernel sizes for max pooling."""
        super().__init__()
        self.stem1 = Conv(c1, cm, 3, 2, act=nn.ReLU())
        self.stem2a = Conv(cm, cm // 2, 2, 1, 0, act=nn.ReLU())
        self.stem2b = Conv(cm // 2, cm, 2, 1, 0, act=nn.ReLU())
        self.stem3 = Conv(cm * 2, cm, 3, 2, act=nn.ReLU())
        self.stem4 = Conv(cm, c2, 1, 1, act=nn.ReLU())
        self.pool = nn.MaxPool2d(kernel_size=2, stride=1, padding=0, ceil_mode=True)

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        x = self.stem1(x)
        x = F.pad(x, [0, 1, 0, 1])
        x2 = self.stem2a(x)
        x2 = F.pad(x2, [0, 1, 0, 1])
        x2 = self.stem2b(x2)
        x1 = self.pool(x)
        x = torch.cat([x1, x2], dim=1)
        x = self.stem3(x)
        x = self.stem4(x)
        return x


class HGBlock(nn.Module):
    """
    HG_Block of PPHGNetV2 with 2 convolutions and LightConv.

    https://github.com/PaddlePaddle/PaddleDetection/blob/develop/ppdet/modeling/backbones/hgnet_v2.py
    """

    def __init__(self, c1, cm, c2, k=3, n=6, lightconv=False, shortcut=False, act=nn.ReLU()):
        """Initializes a CSP Bottleneck with 1 convolution using specified input and output channels."""
        super().__init__()
        block = LightConv if lightconv else Conv
        self.m = nn.ModuleList(block(c1 if i == 0 else cm, cm, k=k, act=act) for i in range(n))
        self.sc = Conv(c1 + n * cm, c2 // 2, 1, 1, act=act)  # squeeze conv
        self.ec = Conv(c2 // 2, c2, 1, 1, act=act)  # excitation conv
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Forward pass of a PPHGNetV2 backbone layer."""
        y = [x]
        y.extend(m(y[-1]) for m in self.m)
        y = self.ec(self.sc(torch.cat(y, 1)))
        return y + x if self.add else y


class SPP(nn.Module):
    """Spatial Pyramid Pooling (SPP) layer https://arxiv.org/abs/1406.4729."""

    def __init__(self, c1, c2, k=(5, 9, 13)):
        """Initialize the SPP layer with input/output channels and pooling kernel sizes."""
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * (len(k) + 1), c2, 1, 1)
        self.m = nn.ModuleList([nn.MaxPool2d(kernel_size=x, stride=1, padding=x // 2) for x in k])

    def forward(self, x):
        """Forward pass of the SPP layer, performing spatial pyramid pooling."""
        x = self.cv1(x)
        return self.cv2(torch.cat([x] + [m(x) for m in self.m], 1))


class SPPF(nn.Module):
    """Spatial Pyramid Pooling - Fast (SPPF) layer for YOLOv5 by Glenn Jocher."""

    def __init__(self, c1, c2, k=5):
        """
        Initializes the SPPF layer with given input/output channels and kernel size.

        This module is equivalent to SPP(k=(5, 9, 13)).
        """
        super().__init__()
        c_ = c1 // 2  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.m = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)

    def forward(self, x):
        """Forward pass through Ghost Convolution block."""
        y = [self.cv1(x)]
        y.extend(self.m(y[-1]) for _ in range(3))
        return self.cv2(torch.cat(y, 1))


class C1(nn.Module):
    """CSP Bottleneck with 1 convolution."""

    def __init__(self, c1, c2, n=1):
        """Initializes the CSP Bottleneck with configurations for 1 convolution with arguments ch_in, ch_out, number."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*(Conv(c2, c2, 3) for _ in range(n)))

    def forward(self, x):
        """Applies cross-convolutions to input in the C3 module."""
        y = self.cv1(x)
        return self.m(y) + y


class C2(nn.Module):
    """CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes a CSP Bottleneck with 2 convolutions and optional shortcut connection."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c2, 1)  # optional act=FReLU(c2)
        # self.attention = ChannelAttention(2 * self.c)  # or SpatialAttention()
        self.m = nn.Sequential(*(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        a, b = self.cv1(x).chunk(2, 1)
        return self.cv2(torch.cat((self.m(a), b), 1))


class C2f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initializes a CSP bottleneck with 2 convolutions and n Bottleneck blocks for faster processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((2 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        return self.cv2(torch.cat(y, 1))


class C3(nn.Module):
    """CSP Bottleneck with 3 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize the CSP Bottleneck with given channels, number, shortcut, groups, and expansion values."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=((1, 1), (3, 3)), e=1.0) for _ in range(n)))

    def forward(self, x):
        """Forward pass through the CSP bottleneck with 2 convolutions."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class C3x(C3):
    """C3 module with cross-convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3TR instance and set default parameters."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.c_ = int(c2 * e)
        self.m = nn.Sequential(*(Bottleneck(self.c_, self.c_, shortcut, g, k=((1, 3), (3, 1)), e=1) for _ in range(n)))


class RepC3(nn.Module):
    """Rep C3."""

    def __init__(self, c1, c2, n=3, e=1.0):
        """Initialize CSP Bottleneck with a single convolution using input channels, output channels, and number."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c1, c2, 1, 1)
        self.m = nn.Sequential(*[RepConv(c_, c_) for _ in range(n)])
        self.cv3 = Conv(c_, c2, 1, 1) if c_ != c2 else nn.Identity()

    def forward(self, x):
        """Forward pass of RT-DETR neck layer."""
        return self.cv3(self.m(self.cv1(x)) + self.cv2(x))


class C3TR(C3):
    """C3 module with TransformerBlock()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize C3Ghost module with GhostBottleneck()."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)
        self.m = TransformerBlock(c_, c_, 4, n)


class C3Ghost(C3):
    """C3 module with GhostBottleneck()."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initialize 'SPP' module with various pooling sizes for spatial pyramid pooling."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(GhostBottleneck(c_, c_) for _ in range(n)))


class GhostBottleneck(nn.Module):
    """Ghost Bottleneck https://github.com/huawei-noah/ghostnet."""

    def __init__(self, c1, c2, k=3, s=1):
        """Initializes GhostBottleneck module with arguments ch_in, ch_out, kernel, stride."""
        super().__init__()
        c_ = c2 // 2
        self.conv = nn.Sequential(
            GhostConv(c1, c_, 1, 1),  # pw
            DWConv(c_, c_, k, s, act=False) if s == 2 else nn.Identity(),  # dw
            GhostConv(c_, c2, 1, 1, act=False),  # pw-linear
        )
        self.shortcut = (
            nn.Sequential(DWConv(c1, c1, k, s, act=False), Conv(c1, c2, 1, 1, act=False)) if s == 2 else nn.Identity()
        )

    def forward(self, x):
        """Applies skip connection and concatenation to input tensor."""
        return self.conv(x) + self.shortcut(x)


class Bottleneck(nn.Module):
    """Standard bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a standard bottleneck module with optional shortcut connection and configurable parameters."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, k[0], 1)
        self.cv2 = Conv(c_, c2, k[1], 1, g=g)
        self.add = shortcut and c1 == c2

    def forward(self, x):
        """Applies the YOLO FPN to input data."""
        return x + self.cv2(self.cv1(x)) if self.add else self.cv2(self.cv1(x))


class BottleneckCSP(nn.Module):
    """CSP Bottleneck https://github.com/WongKinYiu/CrossStagePartialNetworks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes the CSP Bottleneck given arguments for ch_in, ch_out, number, shortcut, groups, expansion."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = nn.Conv2d(c1, c_, 1, 1, bias=False)
        self.cv3 = nn.Conv2d(c_, c_, 1, 1, bias=False)
        self.cv4 = Conv(2 * c_, c2, 1, 1)
        self.bn = nn.BatchNorm2d(2 * c_)  # applied to cat(cv2, cv3)
        self.act = nn.SiLU()
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))

    def forward(self, x):
        """Applies a CSP bottleneck with 3 convolutions."""
        y1 = self.cv3(self.m(self.cv1(x)))
        y2 = self.cv2(x)
        return self.cv4(self.act(self.bn(torch.cat((y1, y2), 1))))


class ResNetBlock(nn.Module):
    """ResNet block with standard convolution layers."""

    def __init__(self, c1, c2, s=1, e=4):
        """Initialize convolution with given parameters."""
        super().__init__()
        c3 = e * c2
        self.cv1 = Conv(c1, c2, k=1, s=1, act=True)
        self.cv2 = Conv(c2, c2, k=3, s=s, p=1, act=True)
        self.cv3 = Conv(c2, c3, k=1, act=False)
        self.shortcut = nn.Sequential(Conv(c1, c3, k=1, s=s, act=False)) if s != 1 or c1 != c3 else nn.Identity()

    def forward(self, x):
        """Forward pass through the ResNet block."""
        return F.relu(self.cv3(self.cv2(self.cv1(x))) + self.shortcut(x))


class ResNetLayer(nn.Module):
    """ResNet layer with multiple ResNet blocks."""

    def __init__(self, c1, c2, s=1, is_first=False, n=1, e=4):
        """Initializes the ResNetLayer given arguments."""
        super().__init__()
        self.is_first = is_first

        if self.is_first:
            self.layer = nn.Sequential(
                Conv(c1, c2, k=7, s=2, p=3, act=True), nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            )
        else:
            blocks = [ResNetBlock(c1, c2, s, e=e)]
            blocks.extend([ResNetBlock(e * c2, c2, 1, e=e) for _ in range(n - 1)])
            self.layer = nn.Sequential(*blocks)

    def forward(self, x):
        """Forward pass through the ResNet layer."""
        return self.layer(x)


class MaxSigmoidAttnBlock(nn.Module):
    """Max Sigmoid attention block."""

    def __init__(self, c1, c2, nh=1, ec=128, gc=512, scale=False):
        """Initializes MaxSigmoidAttnBlock with specified arguments."""
        super().__init__()
        self.nh = nh
        self.hc = c2 // nh
        self.ec = Conv(c1, ec, k=1, act=False) if c1 != ec else None
        self.gl = nn.Linear(gc, ec)
        self.bias = nn.Parameter(torch.zeros(nh))
        self.proj_conv = Conv(c1, c2, k=3, s=1, act=False)
        self.scale = nn.Parameter(torch.ones(1, nh, 1, 1)) if scale else 1.0

    def forward(self, x, guide):
        """Forward process."""
        bs, _, h, w = x.shape

        guide = self.gl(guide)
        guide = guide.view(bs, -1, self.nh, self.hc)
        embed = self.ec(x) if self.ec is not None else x
        embed = embed.view(bs, self.nh, self.hc, h, w)

        aw = torch.einsum("bmchw,bnmc->bmhwn", embed, guide)
        aw = aw.max(dim=-1)[0]
        aw = aw / (self.hc**0.5)
        aw = aw + self.bias[None, :, None, None]
        aw = aw.sigmoid() * self.scale

        x = self.proj_conv(x)
        x = x.view(bs, self.nh, -1, h, w)
        x = x * aw.unsqueeze(2)
        return x.view(bs, -1, h, w)


class C2fAttn(nn.Module):
    """C2f module with an additional attn module."""

    def __init__(self, c1, c2, n=1, ec=128, nh=1, gc=512, shortcut=False, g=1, e=0.5):
        """Initializes C2f module with attention mechanism for enhanced feature extraction and processing."""
        super().__init__()
        self.c = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv((3 + n) * self.c, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(self.c, self.c, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))
        self.attn = MaxSigmoidAttnBlock(self.c, self.c, gc=gc, ec=ec, nh=nh)

    def forward(self, x, guide):
        """Forward pass through C2f layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))

    def forward_split(self, x, guide):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in self.m)
        y.append(self.attn(y[-1], guide))
        return self.cv2(torch.cat(y, 1))


class ImagePoolingAttn(nn.Module):
    """ImagePoolingAttn: Enhance the text embeddings with image-aware information."""

    def __init__(self, ec=256, ch=(), ct=512, nh=8, k=3, scale=False):
        """Initializes ImagePoolingAttn with specified arguments."""
        super().__init__()

        nf = len(ch)
        self.query = nn.Sequential(nn.LayerNorm(ct), nn.Linear(ct, ec))
        self.key = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.value = nn.Sequential(nn.LayerNorm(ec), nn.Linear(ec, ec))
        self.proj = nn.Linear(ec, ct)
        self.scale = nn.Parameter(torch.tensor([0.0]), requires_grad=True) if scale else 1.0
        self.projections = nn.ModuleList([nn.Conv2d(in_channels, ec, kernel_size=1) for in_channels in ch])
        self.im_pools = nn.ModuleList([nn.AdaptiveMaxPool2d((k, k)) for _ in range(nf)])
        self.ec = ec
        self.nh = nh
        self.nf = nf
        self.hc = ec // nh
        self.k = k

    def forward(self, x, text):
        """Executes attention mechanism on input tensor x and guide tensor."""
        bs = x[0].shape[0]
        assert len(x) == self.nf
        num_patches = self.k**2
        x = [pool(proj(x)).view(bs, -1, num_patches) for (x, proj, pool) in zip(x, self.projections, self.im_pools)]
        x = torch.cat(x, dim=-1).transpose(1, 2)
        q = self.query(text)
        k = self.key(x)
        v = self.value(x)

        # q = q.reshape(1, text.shape[1], self.nh, self.hc).repeat(bs, 1, 1, 1)
        q = q.reshape(bs, -1, self.nh, self.hc)
        k = k.reshape(bs, -1, self.nh, self.hc)
        v = v.reshape(bs, -1, self.nh, self.hc)

        aw = torch.einsum("bnmc,bkmc->bmnk", q, k)
        aw = aw / (self.hc**0.5)
        aw = F.softmax(aw, dim=-1)

        x = torch.einsum("bmnk,bkmc->bnmc", aw, v)
        x = self.proj(x.reshape(bs, -1, self.ec))
        return x * self.scale + text


class ContrastiveHead(nn.Module):
    """Implements contrastive learning head for region-text similarity in vision-language models."""

    def __init__(self):
        """Initializes ContrastiveHead with specified region-text similarity parameters."""
        super().__init__()
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        self.logit_scale = nn.Parameter(torch.ones([]) * torch.tensor(1 / 0.07).log())

    def forward(self, x, w):
        """Forward function of contrastive learning."""
        x = F.normalize(x, dim=1, p=2)
        w = F.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class BNContrastiveHead(nn.Module):
    """
    Batch Norm Contrastive Head for YOLO-World using batch norm instead of l2-normalization.

    Args:
        embed_dims (int): Embed dimensions of text and image features.
    """

    def __init__(self, embed_dims: int):
        """Initialize ContrastiveHead with region-text similarity parameters."""
        super().__init__()
        self.norm = nn.BatchNorm2d(embed_dims)
        # NOTE: use -10.0 to keep the init cls loss consistency with other losses
        self.bias = nn.Parameter(torch.tensor([-10.0]))
        # use -1.0 is more stable
        self.logit_scale = nn.Parameter(-1.0 * torch.ones([]))

    def forward(self, x, w):
        """Forward function of contrastive learning."""
        x = self.norm(x)
        w = F.normalize(w, dim=-1, p=2)
        x = torch.einsum("bchw,bkc->bkhw", x, w)
        return x * self.logit_scale.exp() + self.bias


class RepBottleneck(Bottleneck):
    """Rep bottleneck."""

    def __init__(self, c1, c2, shortcut=True, g=1, k=(3, 3), e=0.5):
        """Initializes a RepBottleneck module with customizable in/out channels, shortcuts, groups and expansion."""
        super().__init__(c1, c2, shortcut, g, k, e)
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = RepConv(c1, c_, k[0], 1)


class RepCSP(C3):
    """Repeatable Cross Stage Partial Network (RepCSP) module for efficient feature extraction."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5):
        """Initializes RepCSP layer with given channels, repetitions, shortcut, groups and expansion ratio."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, e=1.0) for _ in range(n)))


class RepNCSPELAN4(nn.Module):
    """CSP-ELAN."""

    def __init__(self, c1, c2, c3, c4, n=1):
        """Initializes CSP-ELAN layer with specified channel sizes, repetitions, and convolutions."""
        super().__init__()
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.Sequential(RepCSP(c3 // 2, c4, n), Conv(c4, c4, 3, 1))
        self.cv3 = nn.Sequential(RepCSP(c4, c4, n), Conv(c4, c4, 3, 1))
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)

    def forward(self, x):
        """Forward pass through RepNCSPELAN4 layer."""
        y = list(self.cv1(x).chunk(2, 1))
        y.extend((m(y[-1])) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))

    def forward_split(self, x):
        """Forward pass using split() instead of chunk()."""
        y = list(self.cv1(x).split((self.c, self.c), 1))
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3])
        return self.cv4(torch.cat(y, 1))


class ELAN1(RepNCSPELAN4):
    """ELAN1 module with 4 convolutions."""

    def __init__(self, c1, c2, c3, c4):
        """Initializes ELAN1 layer with specified channel sizes."""
        super().__init__(c1, c2, c3, c4)
        self.c = c3 // 2
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = Conv(c3 // 2, c4, 3, 1)
        self.cv3 = Conv(c4, c4, 3, 1)
        self.cv4 = Conv(c3 + (2 * c4), c2, 1, 1)


class AConv(nn.Module):
    """AConv."""

    def __init__(self, c1, c2):
        """Initializes AConv module with convolution layers."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 3, 2, 1)

    def forward(self, x):
        """Forward pass through AConv layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        return self.cv1(x)


class ADown(nn.Module):
    """ADown."""

    def __init__(self, c1, c2):
        """Initializes ADown module with convolution layers to downsample input from channels c1 to c2."""
        super().__init__()
        self.c = c2 // 2
        self.cv1 = Conv(c1 // 2, self.c, 3, 2, 1)
        self.cv2 = Conv(c1 // 2, self.c, 1, 1, 0)

    def forward(self, x):
        """Forward pass through ADown layer."""
        x = torch.nn.functional.avg_pool2d(x, 2, 1, 0, False, True)
        x1, x2 = x.chunk(2, 1)
        x1 = self.cv1(x1)
        x2 = torch.nn.functional.max_pool2d(x2, 3, 2, 1)
        x2 = self.cv2(x2)
        return torch.cat((x1, x2), 1)


class SPPELAN(nn.Module):
    """SPP-ELAN."""

    def __init__(self, c1, c2, c3, k=5):
        """Initializes SPP-ELAN block with convolution and max pooling layers for spatial pyramid pooling."""
        super().__init__()
        self.c = c3
        self.cv1 = Conv(c1, c3, 1, 1)
        self.cv2 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv3 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv4 = nn.MaxPool2d(kernel_size=k, stride=1, padding=k // 2)
        self.cv5 = Conv(4 * c3, c2, 1, 1)

    def forward(self, x):
        """Forward pass through SPPELAN layer."""
        y = [self.cv1(x)]
        y.extend(m(y[-1]) for m in [self.cv2, self.cv3, self.cv4])
        return self.cv5(torch.cat(y, 1))


class CBLinear(nn.Module):
    """CBLinear."""

    def __init__(self, c1, c2s, k=1, s=1, p=None, g=1):
        """Initializes the CBLinear module, passing inputs unchanged."""
        super().__init__()
        self.c2s = c2s
        self.conv = nn.Conv2d(c1, sum(c2s), k, s, autopad(k, p), groups=g, bias=True)

    def forward(self, x):
        """Forward pass through CBLinear layer."""
        return self.conv(x).split(self.c2s, dim=1)


class CBFuse(nn.Module):
    """CBFuse."""

    def __init__(self, idx):
        """Initializes CBFuse module with layer index for selective feature fusion."""
        super().__init__()
        self.idx = idx

    def forward(self, xs):
        """Forward pass through CBFuse layer."""
        target_size = xs[-1].shape[2:]
        res = [F.interpolate(x[self.idx[i]], size=target_size, mode="nearest") for i, x in enumerate(xs[:-1])]
        return torch.sum(torch.stack(res + xs[-1:]), dim=0)


class C3f(nn.Module):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, shortcut=False, g=1, e=0.5):
        """Initialize CSP bottleneck layer with two convolutions with arguments ch_in, ch_out, number, shortcut, groups,
        expansion.
        """
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv((2 + n) * c_, c2, 1)  # optional act=FReLU(c2)
        self.m = nn.ModuleList(Bottleneck(c_, c_, shortcut, g, k=((3, 3), (3, 3)), e=1.0) for _ in range(n))

    def forward(self, x):
        """Forward pass through C2f layer."""
        y = [self.cv2(x), self.cv1(x)]
        y.extend(m(y[-1]) for m in self.m)
        return self.cv3(torch.cat(y, 1))


class C3k2(C2f):
    """Faster Implementation of CSP Bottleneck with 2 convolutions."""

    def __init__(self, c1, c2, n=1, c3k=False, e=0.5, g=1, shortcut=True):
        """Initializes the C3k2 module, a faster CSP Bottleneck with 2 convolutions and optional C3k blocks."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(
            C3k(self.c, self.c, 2, shortcut, g) if c3k else Bottleneck(self.c, self.c, shortcut, g) for _ in range(n)
        )


class C3k(C3):
    """C3k is a CSP bottleneck module with customizable kernel sizes for feature extraction in neural networks."""

    def __init__(self, c1, c2, n=1, shortcut=True, g=1, e=0.5, k=3):
        """Initializes the C3k module with specified channels, number of layers, and configurations."""
        super().__init__(c1, c2, n, shortcut, g, e)
        c_ = int(c2 * e)  # hidden channels
        # self.m = nn.Sequential(*(RepBottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))
        self.m = nn.Sequential(*(Bottleneck(c_, c_, shortcut, g, k=(k, k), e=1.0) for _ in range(n)))


class RepVGGDW(torch.nn.Module):
    """RepVGGDW is a class that represents a depth wise separable convolutional block in RepVGG architecture."""

    def __init__(self, ed) -> None:
        """Initializes RepVGGDW with depthwise separable convolutional layers for efficient processing."""
        super().__init__()
        self.conv = Conv(ed, ed, 7, 1, 3, g=ed, act=False)
        self.conv1 = Conv(ed, ed, 3, 1, 1, g=ed, act=False)
        self.dim = ed
        self.act = nn.SiLU()

    def forward(self, x):
        """
        Performs a forward pass of the RepVGGDW block.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x) + self.conv1(x))

    def forward_fuse(self, x):
        """
        Performs a forward pass of the RepVGGDW block without fusing the convolutions.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor after applying the depth wise separable convolution.
        """
        return self.act(self.conv(x))

    @torch.no_grad()
    def fuse(self):
        """
        Fuses the convolutional layers in the RepVGGDW block.

        This method fuses the convolutional layers and updates the weights and biases accordingly.
        """
        conv = fuse_conv_and_bn(self.conv.conv, self.conv.bn)
        conv1 = fuse_conv_and_bn(self.conv1.conv, self.conv1.bn)

        conv_w = conv.weight
        conv_b = conv.bias
        conv1_w = conv1.weight
        conv1_b = conv1.bias

        conv1_w = torch.nn.functional.pad(conv1_w, [2, 2, 2, 2])

        final_conv_w = conv_w + conv1_w
        final_conv_b = conv_b + conv1_b

        conv.weight.data.copy_(final_conv_w)
        conv.bias.data.copy_(final_conv_b)

        self.conv = conv
        del self.conv1


class CIB(nn.Module):
    """
    Conditional Identity Block (CIB) module.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        shortcut (bool, optional): Whether to add a shortcut connection. Defaults to True.
        e (float, optional): Scaling factor for the hidden channels. Defaults to 0.5.
        lk (bool, optional): Whether to use RepVGGDW for the third convolutional layer. Defaults to False.
    """

    def __init__(self, c1, c2, shortcut=True, e=0.5, lk=False):
        """Initializes the custom model with optional shortcut, scaling factor, and RepVGGDW layer."""
        super().__init__()
        c_ = int(c2 * e)  # hidden channels
        self.cv1 = nn.Sequential(
            Conv(c1, c1, 3, g=c1),
            Conv(c1, 2 * c_, 1),
            RepVGGDW(2 * c_) if lk else Conv(2 * c_, 2 * c_, 3, g=2 * c_),
            Conv(2 * c_, c2, 1),
            Conv(c2, c2, 3, g=c2),
        )

        self.add = shortcut and c1 == c2

    def forward(self, x):
        """
        Forward pass of the CIB module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            (torch.Tensor): Output tensor.
        """
        return x + self.cv1(x) if self.add else self.cv1(x)


class C2fCIB(C2f):
    """
    C2fCIB class represents a convolutional block with C2f and CIB modules.

    Args:
        c1 (int): Number of input channels.
        c2 (int): Number of output channels.
        n (int, optional): Number of CIB modules to stack. Defaults to 1.
        shortcut (bool, optional): Whether to use shortcut connection. Defaults to False.
        lk (bool, optional): Whether to use local key connection. Defaults to False.
        g (int, optional): Number of groups for grouped convolution. Defaults to 1.
        e (float, optional): Expansion ratio for CIB modules. Defaults to 0.5.
    """

    def __init__(self, c1, c2, n=1, shortcut=False, lk=False, g=1, e=0.5):
        """Initializes the module with specified parameters for channel, shortcut, local key, groups, and expansion."""
        super().__init__(c1, c2, n, shortcut, g, e)
        self.m = nn.ModuleList(CIB(self.c, self.c, shortcut, e=1.0, lk=lk) for _ in range(n))


class Attention(nn.Module):
    """
    Attention module that performs self-attention on the input tensor.

    Args:
        dim (int): The input tensor dimension.
        num_heads (int): The number of attention heads.
        attn_ratio (float): The ratio of the attention key dimension to the head dimension.

    Attributes:
        num_heads (int): The number of attention heads.
        head_dim (int): The dimension of each attention head.
        key_dim (int): The dimension of the attention key.
        scale (float): The scaling factor for the attention scores.
        qkv (Conv): Convolutional layer for computing the query, key, and value.
        proj (Conv): Convolutional layer for projecting the attended values.
        pe (Conv): Convolutional layer for positional encoding.
    """

    def __init__(self, dim, num_heads=8, attn_ratio=0.5):
        """Initializes multi-head attention module with query, key, and value convolutions and positional encoding."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.key_dim = int(self.head_dim * attn_ratio)
        self.scale = self.key_dim**-0.5
        nh_kd = self.key_dim * num_heads
        h = dim + nh_kd * 2
        self.qkv = Conv(dim, h, 1, act=False)
        self.proj = Conv(dim, dim, 1, act=False)
        self.pe = Conv(dim, dim, 3, 1, g=dim, act=False)

    def forward(self, x):
        """
        Forward pass of the Attention module.

        Args:
            x (torch.Tensor): The input tensor.

        Returns:
            (torch.Tensor): The output tensor after self-attention.
        """
        B, C, H, W = x.shape
        N = H * W
        qkv = self.qkv(x)
        q, k, v = qkv.view(B, self.num_heads, self.key_dim * 2 + self.head_dim, N).split(
            [self.key_dim, self.key_dim, self.head_dim], dim=2
        )

        attn = (q.transpose(-2, -1) @ k) * self.scale
        attn = attn.softmax(dim=-1)
        x = (v @ attn.transpose(-2, -1)).view(B, C, H, W) + self.pe(v.reshape(B, C, H, W))
        x = self.proj(x)
        return x


class PSABlock(nn.Module):
    """
    PSABlock class implementing a Position-Sensitive Attention block for neural networks.

    This class encapsulates the functionality for applying multi-head attention and feed-forward neural network layers
    with optional shortcut connections.

    Attributes:
        attn (Attention): Multi-head attention module.
        ffn (nn.Sequential): Feed-forward neural network module.
        add (bool): Flag indicating whether to add shortcut connections.

    Methods:
        forward: Performs a forward pass through the PSABlock, applying attention and feed-forward layers.

    Examples:
        Create a PSABlock and perform a forward pass
        >>> psablock = PSABlock(c=128, attn_ratio=0.5, num_heads=4, shortcut=True)
        >>> input_tensor = torch.randn(1, 128, 32, 32)
        >>> output_tensor = psablock(input_tensor)
    """

    def __init__(self, c, attn_ratio=0.5, num_heads=4, shortcut=True) -> None:
        """Initializes the PSABlock with attention and feed-forward layers for enhanced feature extraction."""
        super().__init__()

        self.attn = Attention(c, attn_ratio=attn_ratio, num_heads=num_heads)
        self.ffn = nn.Sequential(Conv(c, c * 2, 1), Conv(c * 2, c, 1, act=False))
        self.add = shortcut

    def forward(self, x):
        """Executes a forward pass through PSABlock, applying attention and feed-forward layers to the input tensor."""
        x = x + self.attn(x) if self.add else self.attn(x)
        x = x + self.ffn(x) if self.add else self.ffn(x)
        return x


class PSA(nn.Module):
    """
    PSA class for implementing Position-Sensitive Attention in neural networks.

    This class encapsulates the functionality for applying position-sensitive attention and feed-forward networks to
    input tensors, enhancing feature extraction and processing capabilities.

    Attributes:
        c (int): Number of hidden channels after applying the initial convolution.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        attn (Attention): Attention module for position-sensitive attention.
        ffn (nn.Sequential): Feed-forward network for further processing.

    Methods:
        forward: Applies position-sensitive attention and feed-forward network to the input tensor.

    Examples:
        Create a PSA module and apply it to an input tensor
        >>> psa = PSA(c1=128, c2=128, e=0.5)
        >>> input_tensor = torch.randn(1, 128, 64, 64)
        >>> output_tensor = psa.forward(input_tensor)
    """

    def __init__(self, c1, c2, e=0.5):
        """Initializes the PSA module with input/output channels and attention mechanism for feature extraction."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.attn = Attention(self.c, attn_ratio=0.5, num_heads=self.c // 64)
        self.ffn = nn.Sequential(Conv(self.c, self.c * 2, 1), Conv(self.c * 2, self.c, 1, act=False))

    def forward(self, x):
        """Executes forward pass in PSA module, applying attention and feed-forward layers to the input tensor."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = b + self.attn(b)
        b = b + self.ffn(b)
        return self.cv2(torch.cat((a, b), 1))


class C2PSA(nn.Module):
    """
    C2PSA module with attention mechanism for enhanced feature extraction and processing.

    This module implements a convolutional block with attention mechanisms to enhance feature extraction and processing
    capabilities. It includes a series of PSABlock modules for self-attention and feed-forward operations.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.Sequential): Sequential container of PSABlock modules for attention and feed-forward operations.

    Methods:
        forward: Performs a forward pass through the C2PSA module, applying attention and feed-forward operations.

    Notes:
        This module essentially is the same as PSA module, but refactored to allow stacking more PSABlock modules.

    Examples:
        >>> c2psa = C2PSA(c1=256, c2=256, n=3, e=0.5)
        >>> input_tensor = torch.randn(1, 256, 64, 64)
        >>> output_tensor = c2psa(input_tensor)
    """

    def __init__(self, c1, c2, n=1, e=0.5):
        """Initializes the C2PSA module with specified input/output channels, number of layers, and expansion ratio."""
        super().__init__()
        assert c1 == c2
        self.c = int(c1 * e)
        self.cv1 = Conv(c1, 2 * self.c, 1, 1)
        self.cv2 = Conv(2 * self.c, c1, 1)

        self.m = nn.Sequential(*(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n)))

    def forward(self, x):
        """Processes the input tensor 'x' through a series of PSA blocks and returns the transformed tensor."""
        a, b = self.cv1(x).split((self.c, self.c), dim=1)
        b = self.m(b)
        return self.cv2(torch.cat((a, b), 1))


class C2fPSA(C2f):
    """
    C2fPSA module with enhanced feature extraction using PSA blocks.

    This class extends the C2f module by incorporating PSA blocks for improved attention mechanisms and feature extraction.

    Attributes:
        c (int): Number of hidden channels.
        cv1 (Conv): 1x1 convolution layer to reduce the number of input channels to 2*c.
        cv2 (Conv): 1x1 convolution layer to reduce the number of output channels to c.
        m (nn.ModuleList): List of PSA blocks for feature extraction.

    Methods:
        forward: Performs a forward pass through the C2fPSA module.
        forward_split: Performs a forward pass using split() instead of chunk().

    Examples:
        >>> import torch
        >>> from ultralytics.models.common import C2fPSA
        >>> model = C2fPSA(c1=64, c2=64, n=3, e=0.5)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> output = model(x)
        >>> print(output.shape)
    """

    def __init__(self, c1, c2, n=1, e=0.5):
        """Initializes the C2fPSA module, a variant of C2f with PSA blocks for enhanced feature extraction."""
        assert c1 == c2
        super().__init__(c1, c2, n=n, e=e)
        self.m = nn.ModuleList(PSABlock(self.c, attn_ratio=0.5, num_heads=self.c // 64) for _ in range(n))


class SCDown(nn.Module):
    """
    SCDown module for downsampling with separable convolutions.

    This module performs downsampling using a combination of pointwise and depthwise convolutions, which helps in
    efficiently reducing the spatial dimensions of the input tensor while maintaining the channel information.

    Attributes:
        cv1 (Conv): Pointwise convolution layer that reduces the number of channels.
        cv2 (Conv): Depthwise convolution layer that performs spatial downsampling.

    Methods:
        forward: Applies the SCDown module to the input tensor.

    Examples:
        >>> import torch
        >>> from ultralytics import SCDown
        >>> model = SCDown(c1=64, c2=128, k=3, s=2)
        >>> x = torch.randn(1, 64, 128, 128)
        >>> y = model(x)
        >>> print(y.shape)
        torch.Size([1, 128, 64, 64])
    """

    def __init__(self, c1, c2, k, s):
        """Initializes the SCDown module with specified input/output channels, kernel size, and stride."""
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, k=k, s=s, g=c2, act=False)

    def forward(self, x):
        """Applies convolution and downsampling to the input tensor in the SCDown module."""
        return self.cv2(self.cv1(x))


import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
import numbers





def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')


def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)


class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight


class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)
        assert len(normalized_shape) == 1
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias
class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    From: https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/layers/drop.py
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0], ) + (1, ) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output
class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).

    From: https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/layers/drop.py
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)
class RFAConv(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, stride=1):
        super().__init__()
        self.kernel_size = kernel_size

        self.get_weight = nn.Sequential(nn.AvgPool2d(kernel_size=kernel_size, padding=kernel_size // 2, stride=stride),
                                        nn.Conv2d(in_channel, in_channel * (kernel_size ** 2), kernel_size=1, groups=in_channel, bias=False))
        self.generate_feature = nn.Sequential(
            nn.Conv2d(in_channel, in_channel * (kernel_size ** 2), kernel_size=kernel_size, padding=kernel_size // 2, stride=stride,
                      groups=in_channel, bias=False),
            nn.BatchNorm2d(in_channel * (kernel_size ** 2)),
            nn.ReLU())

        self.conv = nn.Sequential(nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=kernel_size))

    def forward(self, x):
        b, c = x.shape[0:2]
        weight = self.get_weight(x)
        h, w = weight.shape[2:]
        weighted = weight.view(b, c, self.kernel_size ** 2, h, w).softmax(2)
        feature = self.generate_feature(x).view(b, c, self.kernel_size ** 2, h, w)
        weighted_data = feature * weighted
        conv_data = rearrange(weighted_data, 'b c (n1 n2) h w -> b c (h n1) (w n2)', n1=self.kernel_size,
                              n2=self.kernel_size)
        return self.conv(conv_data)
class Attention(nn.Module):
    def __init__(self, dim, num_heads, bias=True):
        super(Attention, self).__init__()
        self.num_heads = num_heads
        self.temperature = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=bias)
        self.qkv_dwconv = nn.Conv2d(dim * 3, dim * 3, kernel_size=3, stride=1, padding=1, groups=dim * 3, bias=bias)
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        b, c, h, w = x.shape

        qkv = self.qkv_dwconv(self.qkv(x))
        q, k, v = qkv.chunk(3, dim=1)

        q = rearrange(q, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        k = rearrange(k, 'b (head c) h w -> b head c (h w)', head=self.num_heads)
        v = rearrange(v, 'b (head c) h w -> b head c (h w)', head=self.num_heads)

        q = torch.nn.functional.normalize(q, dim=-1)
        k = torch.nn.functional.normalize(k, dim=-1)

        attn = (q @ k.transpose(-2, -1)) * self.temperature
        attn = attn.softmax(dim=-1)

        out = (attn @ v)

        out = rearrange(out, 'b head c (h w) -> b (head c) h w', head=self.num_heads, h=h, w=w)

        out = self.project_out(out)
        return out
class FeedForward(nn.Module):
    def __init__(self, dim, ffn_expansion_factor, bias):
        super(FeedForward, self).__init__()

        hidden_features = int(dim*ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features*2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(hidden_features*2, hidden_features*2, kernel_size=3, stride=1, padding=1,
                                groups=hidden_features*2, bias=bias)
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        x1, x2 = self.dwconv(x).chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return x

class HAB(nn.Module):
    def __init__(self, LayerNorm_type, dim, num_heads=8, conv_scale=0.01, ffn_expansion_factor = 2.66, drop_path=0., ):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads)

        self.conv_scale = conv_scale
        self.conv_block = RFAConv(in_channel=dim, out_channel=dim, kernel_size=3)

        self.drop_path = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.mlp = FeedForward(dim, ffn_expansion_factor, bias=False)

    def forward(self, x):
        b, c, h, w = x.shape
        shortcut = x
        x = self.norm1(x)  # 直接对 (b, c, h, w) 进行归一化

        conv_x = self.conv_block(x)
        conv_x = rearrange(conv_x, 'b c h w -> b (h w) c')

        attn_windows = self.attn(x)
        attn_x = rearrange(attn_windows, 'b c h w -> b (h w) c')

        x = rearrange(shortcut, 'b c h w -> b (h w) c') + self.drop_path(attn_x) + conv_x * self.conv_scale
        x = rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)
        x = x + self.drop_path(self.mlp(self.norm2(x)))
        return x

class ChannelTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type):
        super(ChannelTransformerBlock, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn = Attention(dim, num_heads, bias)
        self.norm2 = LayerNorm(dim, LayerNorm_type)
        self.ffn = FeedForward(dim, ffn_expansion_factor, bias)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ffn(self.norm2(x))

        return x


import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks).

    From: https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/layers/drop.py
    """
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0], ) + (1, ) * (x.ndim - 1)  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample  (when applied in main path of residual blocks).

    From: https://github.com/rwightman/pytorch-image-models/blob/master/timm/models/layers/drop.py
    """

    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class ImprovedFeedForward(nn.Module):
    """改进的FeedForward模块，使用GLU激活和深度可分离卷积"""
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False, drop_path_rate=0.1):
        super().__init__()
        
        hidden_features = int(dim * ffn_expansion_factor)
        
        # 输入投影 - 扩展到2倍通道用于GLU
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        
        # 深度可分离卷积 - 高效的空间特征提取
        self.dwconv = nn.Conv2d(
            hidden_features * 2, hidden_features * 2, 
            kernel_size=3, stride=1, padding=1,
            groups=hidden_features * 2, bias=bias
        )
        
        # 输出投影
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        
        # DropPath正则化
        self.drop_path = DropPath(drop_path_rate)
    
    def forward(self, x):
        # 输入投影
        x = self.project_in(x)
        
        # 深度可分离卷积
        x = self.dwconv(x)
        
        # GLU激活 - 将特征分成两半，一个作为门控信号
        x1, x2 = x.chunk(2, dim=1)
        x = F.gelu(x1) * x2  # GLU门控机制
        
        # 输出投影
        x = self.project_out(x)
        
        # DropPath正则化
        return self.drop_path(x)

class FinalGatingModule(nn.Module):
    """最终统一门控模块 - 放在网络最后，统一控制所有特征"""
    def __init__(self, c, reduction=16, drop_path_rate=0.1):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        # 通道门控
        self.channel_gate = nn.Sequential(
            nn.Linear(c, c // reduction),
            nn.ReLU(),
            nn.Linear(c // reduction, c),
            nn.Sigmoid()
        )
        
        # 空间门控
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        
        # DropPath正则化
        self.drop_path = DropPath(drop_path_rate)
    
    def forward(self, x):
        b, c, h, w = x.size()
        
        # 通道门控
        avg_out = self.channel_gate(self.avg_pool(x).view(b, c))
        max_out = self.channel_gate(self.max_pool(x).view(b, c))
        channel_weights = (avg_out + max_out).view(b, c, 1, 1)
        
        # 空间门控
        max_spatial = torch.max(x, dim=1, keepdim=True)[0]
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        spatial_weights = self.spatial_gate(torch.cat([max_spatial, avg_spatial], dim=1))
        
        # 统一门控
        gated = x * channel_weights * spatial_weights
        
        # DropPath正则化
        return self.drop_path(gated)

class DMFTv3(nn.Module):
    """Dual-Modal Fusion Transformer v3 - 双模态融合Transformer v3"""
    def __init__(self, c1, c2, reduction=16, heads=4, window_size=7, dropout=0.1, 
                 drop_path_rate=0.1, use_visualization=False, ffn_expansion_factor=2.66):
        """
        c1: 输入通道数 (concat后)
        c2: 输出通道数
        reduction: 通道压缩比例
        heads: 多头注意力头数
        window_size: 局部窗口大小
        dropout: Dropout概率
        drop_path_rate: DropPath概率
        use_visualization: 是否启用注意力可视化
        ffn_expansion_factor: FeedForward扩展因子
        """
        super().__init__()
        self.c = c1 // 2  # 单模态通道数
        self.ws = window_size
        self.heads = heads
        self.dropout = dropout
        self.drop_path_rate = drop_path_rate
        self.use_visualization = use_visualization
        
        # 改进的特征提取 - 使用FeedForward模块
        self.feature_extract = ImprovedFeedForward(
            c1, ffn_expansion_factor, bias=False, drop_path_rate=drop_path_rate
        )
        
        # 跨模态Transformer
        self.transformer = SimpleCrossModalTransformer(
            self.c, heads, window_size, dropout, drop_path_rate, use_visualization
        )
        
        # 特征融合
        self.fuse = nn.Sequential(
            nn.Conv2d(c1*2, c2, 1),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )
        
        # 残差连接
        self.shortcut = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()
        
        # 最终统一门控 - 放在最后
        self.final_gate = FinalGatingModule(c2, reduction, drop_path_rate)
    
    def forward(self, x):
        identity = self.shortcut(x)
        
        # 分割双模态特征
        ir, vis = torch.chunk(x, 2, dim=1)
        
        # 改进的特征提取分支 - 使用FeedForward
        feature_out = self.feature_extract(x)
        
        # 跨模态Transformer分支
        trans_out = self.transformer(ir, vis)
        
        # 确保两个分支的输出尺寸一致
        if feature_out.shape[2:] != trans_out.shape[2:]:
            # 如果尺寸不匹配，将trans_out调整到feature_out的尺寸
            trans_out = F.interpolate(trans_out, size=feature_out.shape[2:], mode='bilinear', align_corners=False)
        
        # 特征融合
        fused = self.fuse(torch.cat([feature_out, trans_out], dim=1))
        
        # 残差连接
        fused = fused + identity
        
        # 最终统一门控 - 放在最后
        output = self.final_gate(fused)
        
        return output


class SimpleCrossModalTransformer(nn.Module):
    """简化的跨模态Transformer，专注于核心功能，使用DropPath"""
    def __init__(self, dim, heads, window_size, dropout, drop_path_rate=0.1, use_visualization=False):
        super().__init__()
        self.heads = heads
        self.ws = window_size
        self.dim_head = dim // heads
        self.scale = self.dim_head ** -0.5
        self.dropout = dropout
        self.drop_path_rate = drop_path_rate
        self.use_visualization = use_visualization
        
        # 简化的位置编码
        self.pos_embed = SimplePositionEmbedding(dim, window_size)
        
        # 简化的投影层
        self.ir_proj = nn.Conv2d(dim, dim*3, 1)
        self.vis_proj = nn.Conv2d(dim, dim*3, 1)
        
        # 输出投影
        self.proj = nn.Conv2d(dim*2, dim*2, 1)
        self.proj_drop = nn.Dropout(dropout)
        
        # 只用一个层归一化
        self.norm = nn.LayerNorm(dim)
        
        # 使用DropPath
        self.drop_path = DropPath(drop_path_rate)
        
        # 注意力可视化
        if use_visualization:
            self.attention_maps = {}
    
    def forward(self, ir, vis):
        B, C, H, W = ir.shape
        
        # 检查输入尺寸是否合适
        if H % self.ws != 0 or W % self.ws != 0:
            # 如果尺寸不匹配，进行padding
            pad_h = (self.ws - H % self.ws) % self.ws
            pad_w = (self.ws - W % self.ws) % self.ws
            if pad_h > 0 or pad_w > 0:
                ir = F.pad(ir, (0, pad_w, 0, pad_h))
                vis = F.pad(vis, (0, pad_w, 0, pad_h))
                H, W = ir.shape[2], ir.shape[3]
        
        # 归一化
        ir_norm = self.norm(ir.permute(0,2,3,1)).permute(0,3,1,2)
        vis_norm = self.norm(vis.permute(0,2,3,1)).permute(0,3,1,2)
        
        # 添加位置编码
        ir_norm = ir_norm + self.pos_embed(ir_norm)
        vis_norm = vis_norm + self.pos_embed(vis_norm)
        
        # 投影QKV
        ir_qkv = self.ir_proj(ir_norm).reshape(B, 3, self.heads, self.dim_head, H*W).permute(1,0,2,4,3)
        ir_q, ir_k, ir_v = ir_qkv[0], ir_qkv[1], ir_qkv[2]
        
        vis_qkv = self.vis_proj(vis_norm).reshape(B, 3, self.heads, self.dim_head, H*W).permute(1,0,2,4,3)
        vis_q, vis_k, vis_v = vis_qkv[0], vis_qkv[1], vis_qkv[2]
        
        # 窗口划分
        ir_q, ir_k, ir_v = self.window_partition(ir_q, ir_k, ir_v, H, W)
        vis_q, vis_k, vis_v = self.window_partition(vis_q, vis_k, vis_v, H, W)
        
        # 简化的跨模态注意力
        attn_ir, attn_vis = self.simple_attention(ir_q, ir_k, ir_v, vis_q, vis_k, vis_v)
        
        # 窗口还原
        ir_out = self.window_reverse(attn_ir, H, W)
        vis_out = self.window_reverse(attn_vis, H, W)
        
        # 合并模态输出
        out = torch.cat([ir_out, vis_out], dim=1)
        out = out.permute(0,2,3,1).reshape(B, H*W, C*2)
        out = out.permute(0,2,1).view(B, C*2, H, W)
        
        # 应用DropPath
        out = self.drop_path(out)
        
        # 输出投影
        return self.proj_drop(self.proj(out))
    
    def simple_attention(self, ir_q, ir_k, ir_v, vis_q, vis_k, vis_v):
        """简化的注意力机制"""
        # 计算注意力权重
        attn_ir = (ir_q @ vis_k.transpose(-2,-1)) * self.scale
        attn_vis = (vis_q @ ir_k.transpose(-2,-1)) * self.scale
        
        # 保存注意力图用于可视化
        if self.use_visualization:
            self.attention_maps['ir_to_vis'] = attn_ir.detach().cpu()
            self.attention_maps['vis_to_ir'] = attn_vis.detach().cpu()
        
        # 应用dropout
        if self.dropout > 0:
            attn_ir = F.dropout(attn_ir, p=self.dropout, training=self.training)
            attn_vis = F.dropout(attn_vis, p=self.dropout, training=self.training)
        
        # 注意力输出
        ir_out = attn_ir @ vis_v
        vis_out = attn_vis @ ir_v
        
        return ir_out, vis_out
    
    def window_partition(self, q, k, v, H, W):
        """简化的窗口划分"""
        B, heads, N, dim = q.shape
        num_windows_h = H // self.ws
        num_windows_w = W // self.ws
        
        # 重新调整张量形状
        q = q.view(B, heads, H, W, dim)
        k = k.view(B, heads, H, W, dim)
        v = v.view(B, heads, H, W, dim)
        
        # 窗口划分
        q = q.view(B, heads, num_windows_h, self.ws, num_windows_w, self.ws, dim)
        q = q.permute(0,1,2,4,3,5,6).reshape(B*heads*num_windows_h*num_windows_w, self.ws*self.ws, dim)
        
        k = k.view(B, heads, num_windows_h, self.ws, num_windows_w, self.ws, dim)
        k = k.permute(0,1,2,4,3,5,6).reshape(B*heads*num_windows_h*num_windows_w, self.ws*self.ws, dim)
        
        v = v.view(B, heads, num_windows_h, self.ws, num_windows_w, self.ws, dim)
        v = v.permute(0,1,2,4,3,5,6).reshape(B*heads*num_windows_h*num_windows_w, self.ws*self.ws, dim)
        
        return q, k, v
    
    def window_reverse(self, x, H, W):
        """简化的窗口还原"""
        B_heads, N, dim = x.shape
        num_windows_h = H // self.ws
        num_windows_w = W // self.ws
        
        B = B_heads // (self.heads * num_windows_h * num_windows_w)
        
        x = x.view(B, self.heads, num_windows_h, num_windows_w, self.ws, self.ws, dim)
        x = x.permute(0,1,2,4,3,5,6).contiguous()
        x = x.view(B, self.heads, H, W, dim)
        x = x.permute(0,1,4,2,3).reshape(B, self.heads*dim, H, W)
        return x


class SimplePositionEmbedding(nn.Module):
    """简化的位置编码"""
    def __init__(self, dim, window_size):
        super().__init__()
        self.dim = dim
        self.ws = window_size
        
        # 生成简单的位置编码
        pos_embed = torch.randn(1, dim, window_size, window_size) * 0.02
        self.register_buffer('pos_embed', pos_embed)
    
    def forward(self, x):
        B, C, H, W = x.shape
        # 将位置编码扩展到输入尺寸
        pos_embed = F.interpolate(self.pos_embed, size=(H, W), mode='bilinear', align_corners=False)
        return pos_embed.expand(B, -1, -1, -1)


class AttentionVisualizer:
    """注意力可视化工具"""
    def __init__(self):
        self.attention_maps = {}
    
    def visualize_attention(self, attention_maps, save_path=None):
        """可视化注意力图"""
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        
        # 可视化IR到VIS的注意力
        if 'ir_to_vis' in attention_maps:
            ir_attn = attention_maps['ir_to_vis'].mean(dim=0).mean(dim=0)
            axes[0].imshow(ir_attn.numpy(), cmap='hot', interpolation='nearest')
            axes[0].set_title('IR to VIS Attention')
            axes[0].axis('off')
        
        # 可视化VIS到IR的注意力
        if 'vis_to_ir' in attention_maps:
            vis_attn = attention_maps['vis_to_ir'].mean(dim=0).mean(dim=0)
            axes[1].imshow(vis_attn.numpy(), cmap='hot', interpolation='nearest')
            axes[1].set_title('VIS to IR Attention')
            axes[1].axis('off')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()




####处理concat的结果
class DualAttentionFusion(nn.Module):
    def __init__(self, out_channels, in_channels=None, reduction_ratio=16):
        """
        红外与可见光特征融合模块
        
        参数:
            out_channels: 输出通道数
            in_channels: 输入通道数 (concat后，可选，会自动推断)
            reduction_ratio: 通道注意力中的降维比例
        """
        super(DualAttentionFusion, self).__init__()
        
        # 设置输出通道数
        self.out_channels = out_channels
        
        # 如果in_channels未指定，将在forward时动态设置
        self.in_channels = in_channels
        self.reduction_ratio = reduction_ratio
        
        # 延迟初始化，在第一次forward时创建
        self.adjust = None
        self.channel_att = None
        self.spatial_att = None
        self.norm = None
        self._initialized = False

    def _initialize_modules(self, in_channels):
        """延迟初始化模块"""
        if self._initialized:
            return
            
        # 特征调整层 - 使用1x1卷积调整通道数，避免信息损失
        self.adjust = nn.Sequential(
            nn.Conv2d(in_channels, self.out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(self.out_channels),
            nn.ReLU(inplace=True)
        )
        
        # 双路并行注意力机制
        # 通道注意力分支
        self.channel_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(self.out_channels, self.out_channels // self.reduction_ratio, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.out_channels // self.reduction_ratio, self.out_channels, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 空间注意力分支 (简化版)
        self.spatial_att = nn.Sequential(
            nn.Conv2d(self.out_channels, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 归一化层
        self.norm = nn.GroupNorm(8, self.out_channels)  # 使用分组归一化保留更多信息
        
        self._initialized = True

    def forward(self, x):
        """
        前向传播
        
        输入:
            x: 来自concat的特征图 [batch_size, in_channels, H, W]
            
        输出:
            融合后的特征图 [batch_size, out_channels, H, W]
        """
        # 延迟初始化
        if not self._initialized:
            self._initialize_modules(x.shape[1])
        
        # 1. 特征调整
        adjusted = self.adjust(x)
        
        # 2. 双路并行注意力
        # 通道注意力
        channel_att = self.channel_att(adjusted)
        channel_out = adjusted * channel_att
        
        # 空间注意力
        spatial_att = self.spatial_att(adjusted)
        spatial_out = adjusted * spatial_att
        
        # 3. 特征融合与归一化
        fused = channel_out + spatial_out  # 简单相加融合
        normalized = self.norm(fused)
        
        return normalized


####fusion
import torch
import torch.nn as nn
import torch.nn.functional as F

def conv(in_channels, out_channels, kernel_size, bias=True):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2, bias=bias),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True)
    )

class StableMergeBlock(nn.Module):
    def __init__(self, out_channels, in_channels=None, kernel_size=3, bias=True, subspace_dim=16):
        """
        改进的稳定特征融合模块
        
        参数:
            out_channels: 输出通道数
            in_channels: 输入通道数 (可选，会自动推断)
            kernel_size: 卷积核大小
            bias: 是否使用偏置
            subspace_dim: 子空间维度
        
        改进点：
        1. 矩阵奇异问题：添加正则化项防止奇异矩阵
        2. 梯度爆炸：添加梯度裁剪和归一化层
        3. 归一化不足：引入多阶段特征归一化
        """
        super(StableMergeBlock, self).__init__()
        
        self.out_channels = out_channels
        self.in_channels = in_channels
        self.kernel_size = kernel_size
        self.bias = bias
        self.subspace_dim = subspace_dim
        
        # 延迟初始化，在第一次forward时创建
        self.conv_block = None
        self.subnet = None
        self.norm_pre = None
        self.norm_post = None
        self.reg_param = None
        self._initialized = False

    def _initialize_modules(self, in_channels):
        """延迟初始化模块"""
        if self._initialized:
            return
            
        # 传入的in_channels已经是拼接后的总通道数，不需要再乘以2
        actual_in_channels = in_channels
        
        self.conv_block = conv(actual_in_channels, self.out_channels, self.kernel_size, bias=self.bias)
        self.subnet = conv(actual_in_channels, self.subspace_dim, self.kernel_size, bias=self.bias)
        
        # 动态计算GroupNorm的组数，确保能整除通道数
        def get_group_num(channels):
            # 尝试找到合适的组数，优先使用8的倍数
            for groups in [8, 16, 32, 4, 2, 1]:
                if channels % groups == 0:
                    return groups
            return 1  # 如果都不行，使用1组
        
        input_groups = get_group_num(actual_in_channels)
        output_groups = get_group_num(self.out_channels)
        
        # 添加调试信息
        print(f"StableMergeBlock调试: actual_in_channels={actual_in_channels}, out_channels={self.out_channels}")
        print(f"StableMergeBlock调试: input_groups={input_groups}, output_groups={output_groups}")
        
        # 添加特征归一化层
        self.norm_pre = nn.GroupNorm(input_groups, actual_in_channels)  # 输入归一化
        self.norm_post = nn.GroupNorm(output_groups, self.out_channels)     # 输出归一化
        
        # 添加正则化参数
        self.reg_param = nn.Parameter(torch.tensor(1e-4))  # 可学习的正则化系数
        
        self._initialized = True

    def stable_inverse(self, mat, reg_param):
        """
        带正则化的稳定矩阵求逆
        防止奇异矩阵导致的数值不稳定
        """
        # 添加正则化项: mat_reg = mat + λI
        identity = torch.eye(mat.size(-1), device=mat.device).expand_as(mat)
        mat_reg = mat + reg_param * identity
        
        # 使用Cholesky分解提高稳定性
        try:
            L = torch.linalg.cholesky(mat_reg)
            inv_mat = torch.cholesky_inverse(L)
        except RuntimeError:  # 如果Cholesky失败，使用伪逆
            inv_mat = torch.linalg.pinv(mat_reg)
        
        return inv_mat

    def forward(self, x):
        # 处理输入：如果是列表，解包；如果是单个张量，转换为列表
        if isinstance(x, (list, tuple)):
            x, bridge = x
        else:
            # 如果只有一个输入，使用自身作为bridge（这种情况不应该发生，但为了兼容性）
            bridge = x
        
        # 延迟初始化 - 传入拼接后的总通道数
        if not self._initialized:
            total_channels = x.shape[1] + bridge.shape[1]
            self._initialize_modules(total_channels)
        
        # 1. 输入特征归一化
        out = torch.cat([x, bridge], 1)
        out = self.norm_pre(out)
        
        b_, c_, h_, w_ = bridge.shape
        
        # 2. 子空间投影
        sub = self.subnet(out)
        V_t = sub.view(b_, self.subspace_dim, h_ * w_)
        
        # 3. 归一化投影矩阵 (避免梯度爆炸)
        V_t = V_t / (1e-6 + torch.norm(V_t, dim=2, keepdim=True))
        V = V_t.permute(0, 2, 1)
        
        # 4. 计算投影矩阵 (带稳定性处理)
        mat = torch.matmul(V_t, V)
        mat_inv = self.stable_inverse(mat, self.reg_param.abs() + 1e-8)
        project_mat = torch.matmul(mat_inv, V_t)
        
        # 5. 特征重建 (添加梯度裁剪)
        with torch.no_grad():
            project_mat_clamped = project_mat.clamp(-1.0, 1.0)
        
        bridge_ = bridge.view(b_, c_, h_ * w_)
        project_feature = torch.matmul(project_mat_clamped, bridge_.permute(0, 2, 1))
        
        # 6. 重建特征 (使用归一化版本)
        bridge_recon = torch.matmul(V, project_feature).permute(0, 2, 1).view(b_, c_, h_, w_)
        
        # 7. 残差融合
        out = torch.cat([x, bridge_recon], 1)
        out = self.conv_block(out)
        
        # 8. 输出归一化
        out = self.norm_post(out)
        
        return out


#####可以改变通道数的
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np

def drop_path(x, drop_prob: float = 0., training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0. or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0], ) + (1, ) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output

class DropPath(nn.Module):
    """Drop paths (Stochastic Depth) per sample"""
    def __init__(self, drop_prob=None):
        super(DropPath, self).__init__()
        self.drop_prob = drop_prob

    def forward(self, x):
        return drop_path(x, self.drop_prob, self.training)

class ImprovedFeedForward(nn.Module):
    """改进的FeedForward模块，使用GLU激活和深度可分离卷积"""
    def __init__(self, dim, ffn_expansion_factor=2.66, bias=False, drop_path_rate=0.1):
        super().__init__()
        hidden_features = int(dim * ffn_expansion_factor)
        self.project_in = nn.Conv2d(dim, hidden_features * 2, kernel_size=1, bias=bias)
        self.dwconv = nn.Conv2d(
            hidden_features * 2, hidden_features * 2, 
            kernel_size=3, stride=1, padding=1,
            groups=hidden_features * 2, bias=bias
        )
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)
        self.drop_path = DropPath(drop_path_rate)
    
    def forward(self, x):
        x = self.project_in(x)
        x = self.dwconv(x)
        x1, x2 = x.chunk(2, dim=1)
        x = F.gelu(x1) * x2
        x = self.project_out(x)
        return self.drop_path(x)

class FinalGatingModule(nn.Module):
    """最终统一门控模块"""
    def __init__(self, c, reduction=16, drop_path_rate=0.1):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.channel_gate = nn.Sequential(
            nn.Linear(c, c // reduction),
            nn.ReLU(),
            nn.Linear(c // reduction, c),
            nn.Sigmoid()
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(2, 1, kernel_size=7, padding=3),
            nn.Sigmoid()
        )
        self.drop_path = DropPath(drop_path_rate)
    
    def forward(self, x):
        b, c, h, w = x.size()
        avg_out = self.channel_gate(self.avg_pool(x).view(b, c))
        max_out = self.channel_gate(self.max_pool(x).view(b, c))
        channel_weights = (avg_out + max_out).view(b, c, 1, 1)
        max_spatial = torch.max(x, dim=1, keepdim=True)[0]
        avg_spatial = torch.mean(x, dim=1, keepdim=True)
        spatial_weights = self.spatial_gate(torch.cat([max_spatial, avg_spatial], dim=1))
        gated = x * channel_weights * spatial_weights
        return self.drop_path(gated)

class SimpleCrossModalTransformer(nn.Module):
    """简化的跨模态Transformer，专注于核心功能，使用DropPath"""
    def __init__(self, dim, heads, window_size, dropout, drop_path_rate=0.1, use_visualization=False):
        super().__init__()
        self.heads = heads
        self.ws = window_size
        self.dim_head = dim // heads
        self.scale = self.dim_head ** -0.5
        self.dropout = dropout
        self.drop_path_rate = drop_path_rate
        self.use_visualization = use_visualization
        self.pos_embed = SimplePositionEmbedding(dim, window_size)
        self.ir_proj = nn.Conv2d(dim, dim*3, 1)
        self.vis_proj = nn.Conv2d(dim, dim*3, 1)
        self.proj = nn.Conv2d(dim*2, dim*2, 1)
        self.proj_drop = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)
        self.drop_path = DropPath(drop_path_rate)
        if use_visualization:
            self.attention_maps = {}
    
    def forward(self, ir, vis):
        B, C, H, W = ir.shape
        if H % self.ws != 0 or W % self.ws != 0:
            pad_h = (self.ws - H % self.ws) % self.ws
            pad_w = (self.ws - W % self.ws) % self.ws
            if pad_h > 0 or pad_w > 0:
                ir = F.pad(ir, (0, pad_w, 0, pad_h))
                vis = F.pad(vis, (0, pad_w, 0, pad_h))
                H, W = ir.shape[2], ir.shape[3]
        ir_norm = self.norm(ir.permute(0,2,3,1)).permute(0,3,1,2)
        vis_norm = self.norm(vis.permute(0,2,3,1)).permute(0,3,1,2)
        ir_norm = ir_norm + self.pos_embed(ir_norm)
        vis_norm = vis_norm + self.pos_embed(vis_norm)
        ir_qkv = self.ir_proj(ir_norm).reshape(B, 3, self.heads, self.dim_head, H*W).permute(1,0,2,4,3)
        ir_q, ir_k, ir_v = ir_qkv[0], ir_qkv[1], ir_qkv[2]
        vis_qkv = self.vis_proj(vis_norm).reshape(B, 3, self.heads, self.dim_head, H*W).permute(1,0,2,4,3)
        vis_q, vis_k, vis_v = vis_qkv[0], vis_qkv[1], vis_qkv[2]
        ir_q, ir_k, ir_v = self.window_partition(ir_q, ir_k, ir_v, H, W)
        vis_q, vis_k, vis_v = self.window_partition(vis_q, vis_k, vis_v, H, W)
        attn_ir, attn_vis = self.simple_attention(ir_q, ir_k, ir_v, vis_q, vis_k, vis_v)
        ir_out = self.window_reverse(attn_ir, H, W)
        vis_out = self.window_reverse(attn_vis, H, W)
        out = torch.cat([ir_out, vis_out], dim=1)
        out = out.permute(0,2,3,1).reshape(B, H*W, C*2)
        out = out.permute(0,2,1).view(B, C*2, H, W)
        out = self.drop_path(out)
        return self.proj_drop(self.proj(out))
    
    def simple_attention(self, ir_q, ir_k, ir_v, vis_q, vis_k, vis_v):
        attn_ir = (ir_q @ vis_k.transpose(-2,-1)) * self.scale
        attn_vis = (vis_q @ ir_k.transpose(-2,-1)) * self.scale
        if self.use_visualization:
            self.attention_maps['ir_to_vis'] = attn_ir.detach().cpu()
            self.attention_maps['vis_to_ir'] = attn_vis.detach().cpu()
        if self.dropout > 0:
            attn_ir = F.dropout(attn_ir, p=self.dropout, training=self.training)
            attn_vis = F.dropout(attn_vis, p=self.dropout, training=self.training)
        ir_out = attn_ir @ vis_v
        vis_out = attn_vis @ ir_v
        return ir_out, vis_out
    
    def window_partition(self, q, k, v, H, W):
        B, heads, N, dim = q.shape
        num_windows_h = H // self.ws
        num_windows_w = W // self.ws
        q = q.view(B, heads, H, W, dim)
        k = k.view(B, heads, H, W, dim)
        v = v.view(B, heads, H, W, dim)
        q = q.view(B, heads, num_windows_h, self.ws, num_windows_w, self.ws, dim)
        q = q.permute(0,1,2,4,3,5,6).reshape(B*heads*num_windows_h*num_windows_w, self.ws*self.ws, dim)
        k = k.view(B, heads, num_windows_h, self.ws, num_windows_w, self.ws, dim)
        k = k.permute(0,1,2,4,3,5,6).reshape(B*heads*num_windows_h*num_windows_w, self.ws*self.ws, dim)
        v = v.view(B, heads, num_windows_h, self.ws, num_windows_w, self.ws, dim)
        v = v.permute(0,1,2,4,3,5,6).reshape(B*heads*num_windows_h*num_windows_w, self.ws*self.ws, dim)
        return q, k, v
    
    def window_reverse(self, x, H, W):
        B_heads, N, dim = x.shape
        num_windows_h = H // self.ws
        num_windows_w = W // self.ws
        B = B_heads // (self.heads * num_windows_h * num_windows_w)
        x = x.view(B, self.heads, num_windows_h, num_windows_w, self.ws, self.ws, dim)
        x = x.permute(0,1,2,4,3,5,6).contiguous()
        x = x.view(B, self.heads, H, W, dim)
        x = x.permute(0,1,4,2,3).reshape(B, self.heads*dim, H, W)
        return x

class SimplePositionEmbedding(nn.Module):
    """简化的位置编码"""
    def __init__(self, dim, window_size):
        super().__init__()
        self.dim = dim
        self.ws = window_size
        pos_embed = torch.randn(1, dim, window_size, window_size) * 0.02
        self.register_buffer('pos_embed', pos_embed)
    
    def forward(self, x):
        B, C, H, W = x.shape
        pos_embed = F.interpolate(self.pos_embed, size=(H, W), mode='bilinear', align_corners=False)
        return pos_embed.expand(B, -1, -1, -1)

class DMFTv4(nn.Module):
    """Dual-Modal Fusion Transformer v4 - 添加最终1×1卷积调整通道数"""
    def __init__(self, c1, c2, reduction=16, heads=4, window_size=7, dropout=0.1, 
                 drop_path_rate=0.1, use_visualization=False, ffn_expansion_factor=2.66,
                 final_output_channels=64):  # 添加最终输出通道参数
        super().__init__()
        self.c = c1 // 2  # 单模态通道数
        self.ws = window_size
        self.heads = heads
        self.dropout = dropout
        self.drop_path_rate = drop_path_rate
        self.use_visualization = use_visualization
        
        # 特征提取分支
        self.feature_extract = ImprovedFeedForward(
            c1, ffn_expansion_factor, bias=False, drop_path_rate=drop_path_rate
        )
        
        # 跨模态Transformer分支
        self.transformer = SimpleCrossModalTransformer(
            self.c, heads, window_size, dropout, drop_path_rate, use_visualization
        )
        
        # 特征融合层
        self.fuse = nn.Sequential(
            nn.Conv2d(c1*2, c2, 1),
            nn.BatchNorm2d(c2),
            nn.SiLU()
        )
        
        # 残差连接
        self.shortcut = nn.Conv2d(c1, c2, 1) if c1 != c2 else nn.Identity()
        
        # 最终门控模块
        self.final_gate = FinalGatingModule(c2, reduction, drop_path_rate)
        
        # 新增1×1卷积调整通道数到64
        self.final_conv = nn.Sequential(
            nn.Conv2d(c2, final_output_channels, kernel_size=1, stride=1, padding=0),
            nn.BatchNorm2d(final_output_channels),
            nn.SiLU()
        )
    
    def forward(self, x):
        identity = self.shortcut(x)
        
        # 分割双模态特征
        ir, vis = torch.chunk(x, 2, dim=1)
        
        # 特征提取分支
        feature_out = self.feature_extract(x)
        
        # 跨模态Transformer分支
        trans_out = self.transformer(ir, vis)
        
        # 尺寸对齐
        if feature_out.shape[2:] != trans_out.shape[2:]:
            trans_out = F.interpolate(trans_out, size=feature_out.shape[2:], mode='bilinear', align_corners=False)
        
        # 特征融合
        fused = self.fuse(torch.cat([feature_out, trans_out], dim=1))
        
        # 残差连接
        fused = fused + identity
        
        # 最终门控
        gated = self.final_gate(fused)
        
        # 1×1卷积调整通道数到64
        output = self.final_conv(gated)
        
        return output

class AttentionVisualizer:
    """注意力可视化工具"""
    def __init__(self):
        self.attention_maps = {}
    
    def visualize_attention(self, attention_maps, save_path=None):
        fig, axes = plt.subplots(1, 2, figsize=(12, 6))
        if 'ir_to_vis' in attention_maps:
            ir_attn = attention_maps['ir_to_vis'].mean(dim=0).mean(dim=0)
            axes[0].imshow(ir_attn.numpy(), cmap='hot', interpolation='nearest')
            axes[0].set_title('IR to VIS Attention')
            axes[0].axis('off')
        if 'vis_to_ir' in attention_maps:
            vis_attn = attention_maps['vis_to_ir'].mean(dim=0).mean(dim=0)
            axes[1].imshow(vis_attn.numpy(), cmap='hot', interpolation='nearest')
            axes[1].set_title('VIS to IR Attention')
            axes[1].axis('off')
        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        plt.close()

# 测试代码
if __name__ == "__main__":
    # 创建输入张量 (batch_size=2, channels=128, height=32, width=32)
    input_tensor = torch.randn(2, 128, 32, 32)
    
    # 初始化DMFTv4模块
    dmft = DMFTv4(
        c1=128,  # 输入通道数
        c2=64,   # 中间通道数
        heads=4,
        window_size=7,
        final_output_channels=64  # 最终输出通道数
    )
    
    # 前向传播
    output = dmft(input_tensor)
    
    # 验证输出尺寸
    print(f"输入尺寸: {input_tensor.shape}")
    print(f"输出尺寸: {output.shape}")  # 应为 torch.Size([2, 64, 32, 32])


######颈部所需模块
class ASFFmobile(nn.Module):
    def __init__(self, level, rfb=False, vis=False):
        super(ASFFmobile, self).__init__()
        self.level = level
        # 根据实际输入通道数配置
        if level==0:
            # level 0: 处理最高分辨率特征
            # 输入: 第32层(64通道), 第35层(128通道), 第38层(256通道)
            self.stride_level_1 = add_conv(128, 512, 3, 2, leaky=False)  # 128->512
            self.stride_level_2 = add_conv(256, 512, 3, 2, leaky=False)  # 256->512
            self.expand = add_conv(512, 64, 3, 1, leaky=False)  # 512->64
            # 添加上采样层，将80×80上采样到160×160
            self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        elif level==1:
            # level 1: 处理中等分辨率特征
            self.compress_level_0 = add_conv(64, 256, 1, 1, leaky=False)  # 64->256
            self.stride_level_2 = add_conv(256, 256, 3, 2, leaky=False)  # 256->256
            self.expand = add_conv(256, 64, 3, 1, leaky=False)  # 256->64
            # 添加上采样层，将40×40上采样到160×160
            self.upsample = nn.Upsample(scale_factor=4, mode='bilinear', align_corners=False)
        elif level==2:
            # level 2: 处理最低分辨率特征
            self.compress_level_0 = add_conv(64, 128, 1, 1, leaky=False)  # 64->128
            self.compress_level_1 = add_conv(128, 128, 1, 1, leaky=False)  # 128->128
            self.expand = add_conv(128, 64, 3, 1, leaky=False)  # 128->64
            # 添加上采样层，将20×20上采样到160×160
            self.upsample = nn.Upsample(scale_factor=8, mode='bilinear', align_corners=False)

        compress_c = 8 if rfb else 16  #when adding rfb, we use half number of channels to save memory

        # 权重层使用对应的inter_dim作为输入通道数
        if level==0:
            self.weight_level_0 = add_conv(64, compress_c, 1, 1, leaky=False)
            self.weight_level_1 = add_conv(512, compress_c, 1, 1, leaky=False)
            self.weight_level_2 = add_conv(512, compress_c, 1, 1, leaky=False)
        elif level==1:
            self.weight_level_0 = add_conv(256, compress_c, 1, 1, leaky=False)
            self.weight_level_1 = add_conv(128, compress_c, 1, 1, leaky=False)
            self.weight_level_2 = add_conv(256, compress_c, 1, 1, leaky=False)
        elif level==2:
            self.weight_level_0 = add_conv(128, compress_c, 1, 1, leaky=False)
            self.weight_level_1 = add_conv(128, compress_c, 1, 1, leaky=False)
            self.weight_level_2 = add_conv(256, compress_c, 1, 1, leaky=False)

        self.weight_levels = nn.Conv2d(compress_c*3, 3, kernel_size=1, stride=1, padding=0)
        self.vis= vis

    def forward(self, x):
        # 处理输入：如果是列表，解包；如果是单个张量，转换为列表
        if isinstance(x, (list, tuple)):
            x_level_0, x_level_1, x_level_2 = x
        else:
            # 如果只有一个输入，复制三次（这种情况不应该发生，但为了兼容性）
            x_level_0 = x_level_1 = x_level_2 = x
        
        if self.level==0:
            level_0_resized = x_level_0
            level_1_resized = self.stride_level_1(x_level_1)

            level_2_downsampled_inter =F.max_pool2d(x_level_2, 3, stride=2, padding=1)
            level_2_resized = self.stride_level_2(level_2_downsampled_inter)

        elif self.level==1:
            level_0_compressed = self.compress_level_0(x_level_0)
            level_0_resized =F.interpolate(level_0_compressed, scale_factor=2, mode='nearest')
            level_1_resized =x_level_1
            level_2_resized =self.stride_level_2(x_level_2)
        elif self.level==2:
            level_0_compressed = self.compress_level_0(x_level_0)
            level_0_resized =F.interpolate(level_0_compressed, scale_factor=4, mode='nearest')
            level_1_compressed = self.compress_level_1(x_level_1)
            level_1_resized =F.interpolate(level_1_compressed, scale_factor=2, mode='nearest')
            level_2_resized =x_level_2

        # 获取目标尺寸（使用level_0_resized的尺寸作为参考）
        target_size = level_0_resized.shape[-2:]
        
        # 确保所有特征具有相同的空间尺寸
        if level_1_resized.shape[-2:] != target_size:
            level_1_resized = F.interpolate(level_1_resized, size=target_size, mode='bilinear', align_corners=False)
        if level_2_resized.shape[-2:] != target_size:
            level_2_resized = F.interpolate(level_2_resized, size=target_size, mode='bilinear', align_corners=False)

        # 计算权重
        level_0_weight_v = self.weight_level_0(level_0_resized)
        level_1_weight_v = self.weight_level_1(level_1_resized)
        level_2_weight_v = self.weight_level_2(level_2_resized)
        levels_weight_v = torch.cat((level_0_weight_v, level_1_weight_v, level_2_weight_v),1)
        levels_weight = self.weight_levels(levels_weight_v)
        levels_weight = F.softmax(levels_weight, dim=1)

        # 先进行特征融合，再应用权重
        # 将所有特征调整到相同的通道数（使用expand层的输入通道数）
        if self.level == 0:
            target_channels = 512  # expand层的输入通道数
        elif self.level == 1:
            target_channels = 256  # expand层的输入通道数
        else:  # level == 2
            target_channels = 128  # expand层的输入通道数
            
        # 创建通道调整层（如果不存在）
        if not hasattr(self, 'channel_adjust_0'):
            self.channel_adjust_0 = nn.Conv2d(level_0_resized.shape[1], target_channels, 1)
        if not hasattr(self, 'channel_adjust_1'):
            self.channel_adjust_1 = nn.Conv2d(level_1_resized.shape[1], target_channels, 1)
        if not hasattr(self, 'channel_adjust_2'):
            self.channel_adjust_2 = nn.Conv2d(level_2_resized.shape[1], target_channels, 1)
            
        # 调整通道数
        level_0_adjusted = self.channel_adjust_0(level_0_resized)
        level_1_adjusted = self.channel_adjust_1(level_1_resized)
        level_2_adjusted = self.channel_adjust_2(level_2_resized)
        
        # 应用权重融合
        fused_out_reduced = level_0_adjusted * levels_weight[:,0:1,:,:]+\
                            level_1_adjusted * levels_weight[:,1:2,:,:]+\
                            level_2_adjusted * levels_weight[:,2:,:,:]

        out = self.expand(fused_out_reduced)
        
        # 上采样到160×160
        out = self.upsample(out)

        if self.vis:
            return out, levels_weight, fused_out_reduced.sum(dim=1)
        else:
            return out
def add_conv(in_ch, out_ch, ksize, stride, leaky=True):
    """
    Add a conv2d / batchnorm / leaky ReLU block.
    Args:
        in_ch (int): number of input channels of the convolution layer.
        out_ch (int): number of output channels of the convolution layer.
        ksize (int): kernel size of the convolution layer.
        stride (int): stride of the convolution layer.
    Returns:
        stage (Sequential) : Sequential layers composing a convolution block.
    """
    stage = nn.Sequential()
    pad = (ksize - 1) // 2
    stage.add_module('conv', nn.Conv2d(in_channels=in_ch,
                                       out_channels=out_ch, kernel_size=ksize, stride=stride,
                                       padding=pad, bias=False))
    stage.add_module('batch_norm', nn.BatchNorm2d(out_ch))
    if leaky:
        stage.add_module('leaky', nn.LeakyReLU(0.1))
    else:
        stage.add_module('relu6', nn.ReLU6(inplace=True))
    return stage

class Mergeblock(nn.Module):
    def __init__(self, n_feat, kernel_size, bias, subspace_dim=16):
        """
        Shallow Feature Fusion module.

        根据论文描述，实现对浅层细节特征 x 和深层语义特征 y(此处为 bridge) 的
        自适应加权融合：

            Y = W_s' * x + W_d' * y

        其中：
            W_s' = σ(W_s) / (σ(W_s) + σ(W_d))
            W_d' = σ(W_d) / (σ(W_s) + σ(W_d))

        W_s, W_d 为可学习标量，初始化为 0.8 和 0.2。

        为了兼容现有 YAML / parse_model，保留 (n_feat, kernel_size, bias, subspace_dim)
        的初始化参数，但仅用来匹配接口，不参与计算。
        """
        super(Mergeblock, self).__init__()
        # 目标输出通道数（由 YAML 中的 n_feat 指定）
        self.n_feat = n_feat
        # 可学习标量权重，初始化为 0.8（浅层）和 0.2（深层）
        self.Ws = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
        self.Wd = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
        self.sigmoid = nn.Sigmoid()

        # 延迟初始化的通道对齐层：在第一次 forward 根据 x、bridge 的通道数创建
        self.proj_x = None
        self.proj_bridge = None

    def forward(self, inputs):
        """
        inputs: [x, bridge]
            x      - 浅层特征 (shallow feature)
            bridge - 深层特征 (deep feature)

        返回:
            融合后的特征 Y = W_s' * x + W_d' * bridge
        """
        x, bridge = inputs

        # 空间尺寸必须一致
        assert x.shape[2:] == bridge.shape[2:], \
            f"Mergeblock expects spatial sizes to match, got {x.shape[2:]} and {bridge.shape[2:]}"

        # 第一次前向时，根据通道数构建 1×1 卷积，将两路特征都对齐到 n_feat 维
        if self.proj_x is None or self.proj_bridge is None:
            c_x = x.shape[1]
            c_b = bridge.shape[1]
            self.proj_x = nn.Conv2d(c_x, self.n_feat, kernel_size=1, bias=True)
            self.proj_bridge = nn.Conv2d(c_b, self.n_feat, kernel_size=1, bias=True)

        # 通道对齐
        x_proj = self.proj_x(x)          # [B, n_feat, H, W]
        bridge_proj = self.proj_bridge(bridge)  # [B, n_feat, H, W]

        # 约束到 (0, 1)
        ws = self.sigmoid(self.Ws)
        wd = self.sigmoid(self.Wd)

        # 归一化，得到 W_s' 和 W_d'，并保证 W_s' + W_d' = 1
        denom = ws + wd + 1e-6  # 防止除零
        ws_norm = ws / denom
        wd_norm = wd / denom

        # 加权融合（按通道对齐后的特征）
        y = ws_norm * x_proj + wd_norm * bridge_proj
        return y

