import torch
import torch.nn as nn
from timm.layers import to_2tuple,DropPath
from Module import LKET as LT
import Module
import torch.nn.functional as F

class PartialBSConvU(nn.Module):

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1,
                 dilation=1, bias=True, padding_mode="zeros", with_ln=False, bn_kwargs=None):
        super().__init__()
        self.with_ln = with_ln
        # check arguments
        if bn_kwargs is None:
            bn_kwargs = {}

        # pointwise
        self.pw = torch.nn.Conv2d(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=(1, 1),
            stride=1,
            padding=0,
            dilation=1,
            groups=1,
            bias=False,
        )


    def forward(self, fea):
        fea = self.pw(fea)
        return fea

class ChannelAttention(nn.Module):
    """Channel attention used in RCAN.
    Args:
        num_feat (int): Channel number of intermediate features.
        squeeze_factor (int): Channel squeeze factor. Default: 16.
    """

    def __init__(self, num_feat, squeeze_factor=16):
        super(ChannelAttention, self).__init__()
        self.attention = nn.Sequential(
            nn.AdaptiveMaxPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 3, padding=1),
            nn.Sigmoid())
        self.attention_1 = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(num_feat, num_feat // squeeze_factor, 1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(num_feat // squeeze_factor, num_feat, 1, padding=0),
            nn.Sigmoid())
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        y1 = self.attention(x)
        y2 = self.attention_1(x)+x
        out = self.sigmoid(y1+y2)*x
        return out


class SLKA(nn.Module):
    def __init__(self, n_feats, shrink=2, scale=2):
        super().__init__()
        f = int(n_feats*shrink)
        self.head = nn.Conv2d(n_feats, f, 1)
        self.block7 = nn.Sequential(
            nn.Conv2d(f // 2, f // 2, kernel_size=(1, 5), stride=(1, 1), padding=(0, (5 - 1) // 2), groups=f // 2),
            nn.GELU(),
            nn.Conv2d(f // 2, f // 2, kernel_size=(5, 1), stride=(1, 1), padding=((5 - 1) // 2, 0), groups=f // 2),
        )
        self.Conv = nn.Conv2d(f, f, kernel_size=3, stride=1, padding=1)
        self.Conv1 = nn.Conv2d(f, f, kernel_size=3, stride=1, padding=1)
        self.LKA = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(f, f, kernel_size=3, stride=1, padding=1, groups=1),
            nn.ReLU(),
            nn.Conv2d(f, f,  kernel_size=5, stride=1, padding=2, groups=1),
        )
        self.activation = nn.GELU()
        self.ca = ChannelAttention(f, 30)
        self.block5 = nn.Sequential(
            nn.Conv2d(f // 2, f // 2, kernel_size=(1, 5), stride=(1, 1), padding=(0, (5 - 1) // 2), groups=f // 2),
            nn.GELU(),
            nn.Conv2d(f // 2, f // 2, kernel_size=(5, 1), stride=(1, 1), padding=((5 - 1) // 2, 0), groups=f // 2),
        )
        self.tail = nn.Conv2d(f, n_feats, 1)
        self.scale = scale

    def forward(self, x):
        c1 = self.Conv(self.activation(self.head(x)))
        x1, x2 = torch.chunk(c1, 2, dim=1)
        x_2 = self.block5(x2)
        x_1 = self.block7(x1)
        x_ = torch.cat([x_2, x_1], dim=1)
        c2 = self.ca(x_)+self.LKA(c1)
        a = self.tail(F.sigmoid(self.Conv1(c2))*c1)
        return a

class StripBlock(nn.Module):
    def __init__(self, dim, k1=1, k2=7):
        super().__init__()
        self.conv0 = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=(1, 3), stride=(1,1), padding=(0,(3-1)//2), groups=dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=(3, 1), stride=(1,1), padding=((3-1)//2,0),  groups=dim),
        )
        self.conv_spatial1 = nn.Conv2d(dim, dim, kernel_size=(k1, k2), stride=1, padding=(k1//2, k2//2), groups=dim)
        self.conv_spatial2 = nn.Conv2d(dim, dim, kernel_size=(k2, k1), stride=1, padding=(k2//2, k1//2), groups=dim)
        self.conv1 = nn.Conv2d(dim, dim, kernel_size=3, stride=1, padding=1)
        self.act = nn.GELU()

    def forward(self, x):
        attn = self.conv_spatial1(x)
        attn = self.conv_spatial2(self.act(attn))
        attn = self.conv1(self.act(attn))+x
        return attn

class ConvBN(torch.nn.Sequential):
    def __init__(self, in_planes, out_planes, kernel_size=1, stride=1, padding=0, dilation=1, groups=1, with_bn=True):
        super().__init__()
        self.add_module('conv', torch.nn.Conv2d(in_planes, out_planes, kernel_size, stride, padding, dilation, groups))
        if with_bn:
            self.add_module('bn', torch.nn.BatchNorm2d(out_planes))
            torch.nn.init.constant_(self.bn.weight, 1)
            torch.nn.init.constant_(self.bn.bias, 0)

def make_model(args, parent=False):
    model = LTRF()
    return model

class LTRF(nn.Module):
    def __init__(self, in_nc=3, nf=56, ratio=10, num_modules=8, out_nc=3, upscale=4):    #upscale=4，这里决定了放大几倍
        super(LTRF, self).__init__()
        self.fea_conv = nn.Conv2d(in_nc, nf, 1)
        self.fa = PartialBSConvU(in_nc, nf, kernel_size=1)
        self.fea = SLKA(nf)
        self.T1 = LT(nf)
        self.T2 = LT(nf)
        self.T3 = LT(nf)
        self.T4 = LT(nf)
        self.T5 = LT(nf)
        self.T6 = LT(nf)
        self.T7 = LT(nf)
        self.T8 = LT(nf)
        self.spatial_gating_unit = StripBlock(nf)
        self.c = Module.conv_block(nf * num_modules, nf, kernel_size=1, act_type='gelu')
        upsample_block = Module.pixelshuffle_block
        self.upsampler = upsample_block(nf, out_nc, upscale_factor=upscale)

    def forward(self, input):
        out_fea = self.spatial_gating_unit(self.fea_conv(input))
        out_T1 = self.T1(out_fea)
        out_T2 = self.T2(out_T1)
        out_T3 = self.T3(out_T2)
        out_T4 = self.T4(out_T3)
        out_T5 = self.T5(out_T4)
        out_T6 = self.T6(out_T5)
        out_T7 = self.T7(out_T6)
        out_T8 = self.T8(out_T7)
        out_B = self.c(torch.cat([out_T1,out_T2,out_T3,out_T4,out_T5,out_T6,out_T7,out_T8], dim=1))
        out_lr = self.fea(out_B)
        output = self.upsampler(out_lr++self.fa(input))

        return output


class PatchEmbed(nn.Module):
    """ Image to Patch Embedding
    """

    def __init__(self, img_size=224, patch_size=16, in_chans=3, embed_dim=768):
        super().__init__()
        img_size = to_2tuple(img_size)
        patch_size = to_2tuple(patch_size)

        self.img_size = img_size
        self.patch_size = patch_size
        # assert img_size[0] % patch_size[0] == 0 and img_size[1] % patch_size[1] == 0, \
        #     f"img_size {img_size} should be divided by patch_size {patch_size}."
        self.H, self.W = img_size[0] // patch_size[0], img_size[1] // patch_size[1]
        self.num_patches = self.H * self.W
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x):
        B, C, H, W = x.shape

        x = self.proj(x).flatten(2).transpose(1, 2)
        x = self.norm(x)
        H, W = H // self.patch_size[0], W // self.patch_size[1]

        return x, (H, W)


if __name__ == '__main__':
    model =LTRF(nf=64).cuda()
    x = torch.randn(1, 3, 64, 64).cuda()
    output = model(x)
    print(output.shape)
