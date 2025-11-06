import math, torch, torch.nn as nn

def expand_first_conv_in_channels(unet, extra_in_channels: int):
    """
    Expand UNet's input conv to accept extra channels by padding weights with zeros.
    For SD1.x UNet, conv_in has shape (out_c, 4, k, k). We make it (out_c, 4+extra, k, k).
    """
    conv = unet.conv_in
    w = conv.weight  # (out_c, in_c, k, k)
    out_c, in_c, k1, k2 = w.shape
    assert in_c == 4, f"Expected base in_channels=4 for SD1.x UNet, got {in_c}"
    new_weight = torch.zeros(out_c, in_c + extra_in_channels, k1, k2, device=w.device, dtype=w.dtype)
    new_weight[:, :in_c] = w
    conv.weight = nn.Parameter(new_weight)
    if conv.bias is not None:
        conv.bias = nn.Parameter(conv.bias.clone())
    conv.in_channels = in_c + extra_in_channels
    return unet

def make_position_ids(L: int) -> torch.Tensor:
    return torch.arange(L, dtype=torch.long)

class LearnedPositionalEncoding(nn.Module):
    def __init__(self, max_len: int, dim: int):
        super().__init__()
        self.emb = nn.Embedding(max_len, dim)

    def forward(self, L: int):
        ids = torch.arange(L, dtype=torch.long, device=self.emb.weight.device)
        return self.emb(ids)[None, ...]  # (1, L, dim)
