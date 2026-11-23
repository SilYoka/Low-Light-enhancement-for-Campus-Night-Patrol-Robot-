# zero_dce_model.py
# Minimal Zero-DCE model (reference-style, lightweight)
# This file defines ZeroDCE class and a helper to load weights.

import torch
import torch.nn as nn
import torch.nn.functional as F

# Small building block
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, k=3, s=1, p=1):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, out_ch, kernel_size=k, stride=s, padding=p)
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.act(self.bn(self.conv(x)))

# Zero-DCE simplified network: generates curve parameters
class ZeroDCE(nn.Module):
    def __init__(self, in_ch=3):
        super().__init__()
        # a small shallow net as commonly used in Zero-DCE implementations
        self.conv1 = ConvBlock(in_ch, 32)
        self.conv2 = ConvBlock(32, 32)
        self.conv3 = ConvBlock(32, 32)
        self.conv4 = ConvBlock(32, 32)
        # final conv to produce 24 channels (for multiple iterative curve maps)
        self.conv_out = nn.Conv2d(32, 24, kernel_size=3, padding=1)
        # we will use 8 iterations of enhancement (map size 3 per iteration -> 3*8=24)
        self.tanh = nn.Tanh()

    def forward(self, x):
        # x expected [B,3,H,W] in range [0,1]
        x1 = self.conv1(x)
        x2 = self.conv2(x1)
        x3 = self.conv3(x2)
        x4 = self.conv4(x3)
        A = self.tanh(self.conv_out(x4))  # [-1,1]
        # reshape: [B, 8, 3, H, W] -> 8 iterations each with 3-channel adjustment map
        B, C, H, W = A.shape
        A = A.view(B, 8, 3, H, W)
        # iterative enhancement: apply curve maps sequentially
        enhanced = x
        for i in range(8):
            a = A[:, i, :, :, :]
            # simple curve: enhanced = enhanced + a * (enhanced^2 - enhanced)
            enhanced = enhanced + a * (enhanced * enhanced - enhanced)
            # clamp inside loop to keep values stable
            enhanced = torch.clamp(enhanced, 0.0, 1.0)
        return enhanced

def load_weights(model, weight_path, device='cpu'):
    sd = torch.load(weight_path, map_location=device)
    # sd may have 'state_dict' wrapper
    if 'state_dict' in sd:
        sd = sd['state_dict']
    # try to adapt keys if they were saved with module. prefix
    new_sd = {}
    for k, v in sd.items():
        if k.startswith('module.'):
            new_sd[k[7:]] = v
        else:
            new_sd[k] = v
    model.load_state_dict(new_sd, strict=False)
    return model
