"""DeepFilterNet3 as a streaming network laid out for the Apple Neural Engine.

Architecture and weights: Hendrik Schroeter, https://github.com/Rikorose/DeepFilterNet (MIT / Apache-2.0).
Differences from the training code:
  * each step makes 1 output frame (10 ms); the causal convolutions get their history as input
  * GRUs and grouped linears are 1x1 convolutions on [1, C, 1, 1] tensors
  * all recurrent state is one explicit [1, 1280, 1, 1] tensor (enc 256 | erb 2x256 | df 2x256)
"""
import torch
from torch import nn

ERB_HIST, DF_HIST = 3, 7   # feature frames the network looks at


def grouped(w):
    """GroupedLinearEinsum weight [G, I/G, H/G] -> grouped 1x1 convolution."""
    g, i, h = w.shape
    c = nn.Conv2d(g * i, g * h, 1, groups=g, bias=False)
    c.weight.data = w.permute(0, 2, 1).reshape(g * h, i, 1, 1).clone()
    return c


def linear(w, b):
    c = nn.Conv2d(w.shape[1], w.shape[0], 1)
    c.weight.data, c.bias.data = w[:, :, None, None].clone(), b.clone()
    return c


class GRUStep(nn.Module):
    def __init__(self, sd, pre, layer):
        super().__init__()
        g = lambda n: sd[f"{pre}.{n}_l{layer}"]
        self.H = H = g("weight_hh").shape[1]
        wi, wh, bi, bh = g("weight_ih"), g("weight_hh"), g("bias_ih"), g("bias_hh")
        self.x_rz, self.h_rz = linear(wi[:2*H], bi[:2*H]), linear(wh[:2*H], bh[:2*H])
        self.x_n, self.h_n = linear(wi[2*H:], bi[2*H:]), linear(wh[2*H:], bh[2*H:])

    def forward(self, x, h):
        r, z = torch.sigmoid(self.x_rz(x) + self.h_rz(h)).split(self.H, 1)
        n = torch.tanh(self.x_n(x) + r * self.h_n(h))
        return n + z * (h - n)


class ConvAct(nn.Module):
    """[conv] (+ pointwise) + batch norm + activation, weights found by shape order in the checkpoint."""
    def __init__(self, sd, pre, act="relu", fstride=1, transposed=False):
        super().__init__()
        idx = sorted({int(k[len(pre)+1:].split(".")[0]) for k in sd if k.startswith(pre + ".")})
        layers = []
        for n, i in enumerate(idx):
            p = f"{pre}.{i}"
            w = sd[f"{p}.weight"]
            if w.dim() == 4 and n == 0 and transposed:
                ch = w.shape[0]
                g = ch // w.shape[1] if w.shape[1] == 1 else 1
                m = nn.ConvTranspose2d(ch, w.shape[1]*g, w.shape[2:], stride=(1, fstride), padding=(0, 1),
                                       output_padding=(0, 1), groups=g, bias=False)
                m.weight.data = w.clone()
            elif w.dim() == 4:
                inp = self.inputs(pre) if n == 0 else w.shape[1]
                m = nn.Conv2d(inp, w.shape[0], w.shape[2:], stride=(1, fstride if n == 0 else 1),
                              padding=(0, w.shape[3] // 2), groups=inp // w.shape[1], bias=False)
                m.weight.data = w.clone()
            else:
                m = nn.BatchNorm2d(w.shape[0])
                m.load_state_dict({k: sd[f"{p}.{k}"] for k in
                                   ("weight", "bias", "running_mean", "running_var", "num_batches_tracked")})
            layers.append(m)
        layers.append(nn.ReLU() if act == "relu" else nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    @staticmethod
    def inputs(pre):
        return {"enc.erb_conv0": 1, "enc.df_conv0": 2}.get(pre, 64)

    def forward(self, x):
        return self.net(x)


class StreamingDFN3(nn.Module):
    def __init__(self, sd):
        super().__init__()
        E, R, D = "enc.", "erb_dec.", "df_dec."
        self.erb_conv0 = ConvAct(sd, E+"erb_conv0")
        self.erb_conv1 = ConvAct(sd, E+"erb_conv1", fstride=2)
        self.erb_conv2 = ConvAct(sd, E+"erb_conv2", fstride=2)
        self.erb_conv3 = ConvAct(sd, E+"erb_conv3")
        self.df_conv0 = ConvAct(sd, E+"df_conv0")
        self.df_conv1 = ConvAct(sd, E+"df_conv1", fstride=2)
        self.df_fc_emb = grouped(sd[E+"df_fc_emb.0.weight"])
        self.enc_in, self.enc_out = (grouped(sd[E+f"emb_gru.linear_{d}.0.weight"]) for d in ("in", "out"))
        self.enc_gru = GRUStep(sd, E+"emb_gru.gru", 0)
        self.lsnr = linear(sd[E+"lsnr_fc.0.weight"], sd[E+"lsnr_fc.0.bias"])
        self.erb_in, self.erb_out = (grouped(sd[R+f"emb_gru.linear_{d}.0.weight"]) for d in ("in", "out"))
        self.erb_gru = nn.ModuleList(GRUStep(sd, R+"emb_gru.gru", i) for i in range(2))
        for n in ("conv3p", "convt3", "conv2p", "conv1p", "conv0p"):
            setattr(self, n, ConvAct(sd, R+n))
        for n in ("convt2", "convt1"):
            setattr(self, n, ConvAct(sd, R+n, fstride=2, transposed=True))
        self.conv0_out = ConvAct(sd, R+"conv0_out", act="sigmoid")
        self.df_convp = ConvAct(sd, D+"df_convp")
        self.df_in = grouped(sd[D+"df_gru.linear_in.0.weight"])
        self.df_gru = nn.ModuleList(GRUStep(sd, D+"df_gru.gru", i) for i in range(2))
        self.df_skip = grouped(sd[D+"df_skip.weight"])
        self.df_out = grouped(sd[D+"df_out.0.weight"])

    def forward(self, erb, spec, h):
        """erb [1,1,3,32], spec [1,2,7,96] (oldest first), h [1,1280,1,1]"""
        h0, h1, h2, h3, h4 = h.split(256, 1)
        e0 = self.erb_conv0(erb)
        e1 = self.erb_conv1(e0)
        e2 = self.erb_conv2(e1)
        e3 = self.erb_conv3(e2)
        c0 = self.df_conv0(spec)                       # 5 frames, for the 5-tap pathway conv
        c1 = self.df_conv1(c0[:, :, 4:5])
        cemb = torch.relu(self.df_fc_emb(c1.permute(0, 3, 2, 1).reshape(1, 3072, 1, 1)))
        emb = e3.permute(0, 3, 2, 1).reshape(1, 512, 1, 1) + cemb
        h0 = self.enc_gru(torch.relu(self.enc_in(emb)), h0)
        emb = torch.relu(self.enc_out(h0))
        lsnr = torch.sigmoid(self.lsnr(emb)) * 50 - 15

        h1 = self.erb_gru[0](torch.relu(self.erb_in(emb)), h1)
        h2 = self.erb_gru[1](h1, h2)
        d = torch.relu(self.erb_out(h2)).reshape(1, 8, 1, 64).permute(0, 3, 2, 1)
        d = self.convt3(self.conv3p(e3) + d)
        d = self.convt2(self.conv2p(e2) + d)
        d = self.convt1(self.conv1p(e1) + d)
        mask = self.conv0_out(self.conv0p(e0) + d)

        h3 = self.df_gru[0](torch.relu(self.df_in(emb)), h3)
        h4 = self.df_gru[1](h3, h4)
        c = torch.tanh(self.df_out(h4 + self.df_skip(emb)))
        coefs = c.reshape(1, 96, 1, 10).permute(0, 3, 2, 1) + self.df_convp(c0)
        return mask, coefs, lsnr, torch.cat([h0, h1, h2, h3, h4], 1)


class TwoFrames(nn.Module):
    """Two consecutive steps in one call. For a single step Core ML's planner considers the trip to the
    Neural Engine too expensive and stays on the CPU; with two it uses the Neural Engine."""
    def __init__(self, step):
        super().__init__()
        self.step = step

    def forward(self, erb, spec, h):
        """erb [1,1,4,32], spec [1,2,8,96] (oldest first), h [1,1280,1,1]"""
        m0, c0, _, h = self.step(erb[:, :, 0:3], spec[:, :, 0:7], h)
        m1, c1, l, h = self.step(erb[:, :, 1:4], spec[:, :, 1:8], h)
        return torch.cat([m0, m1], 2), torch.cat([c0, c1], 2), l, h


def load(path):
    sd = torch.load(path, map_location="cpu", weights_only=True)
    m = StreamingDFN3(sd).eval()
    return m, sd
