"""
reduced_tcn_model.py

Dilated, causal TCN for the reduced phi->flux model.

Input:
  X: [B, Tc, F]

Output:
  Y: [B, H, out_dim], default out_dim=8:
    [Qi, Qe, Gamma, I, Mn2, Mkr2, Re(phi_z), Im(phi_z)] per horizon.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CausalConv1d(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, dilation=1):
        self._pad = (kernel_size - 1) * dilation
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            padding=0,
            dilation=dilation,
        )

    def forward(self, x):
        x = F.pad(x, (self._pad, 0))
        return super().forward(x)


class TCNBlock(nn.Module):
    def __init__(self, channels, kernel_size=3, dilation=1, dropout=0.0):
        super().__init__()
        self.conv1 = CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.conv2 = CausalConv1d(channels, channels, kernel_size, dilation=dilation)
        self.norm1 = nn.BatchNorm1d(channels)
        self.norm2 = nn.BatchNorm1d(channels)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        out = self.conv1(x)
        out = self.norm1(out)
        out = torch.relu(out)
        out = self.drop(out)

        out = self.conv2(out)
        out = self.norm2(out)
        out = torch.relu(out)
        out = self.drop(out)

        out = out + x
        return out


class ReducedTCNPhiFlux(nn.Module):
    def __init__(
        self,
        Tc: int,
        horizons,
        in_dim: int,
        out_dim: int = 8,
        channels: int = 64,
        num_layers: int = 4,
        kernel_size: int = 3,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.Tc = Tc
        self.horizons = list(horizons)
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.channels = channels

        self.input_proj = nn.Linear(in_dim, channels)

        layers = []
        for i in range(num_layers):
            dilation = 2 ** i
            layers.append(
                TCNBlock(
                    channels=channels,
                    kernel_size=kernel_size,
                    dilation=dilation,
                    dropout=dropout,
                )
            )
        self.tcn = nn.Sequential(*layers)
        self.head = nn.Linear(channels, len(self.horizons) * out_dim)

           # (inside your model class, after you define self.head etc.)
        self.student_flux_head = nn.Sequential(
          nn.Linear(self.out_dim - 3, 64),  # 5 -> 64
          nn.ReLU(inplace=True),
          nn.Linear(64, 32),
          nn.ReLU(inplace=True),
          nn.Linear(32, 3)                  # -> [Qi, Qe, Gamma]
        )


       # self.head = nn.Sequential(
       # nn.Linear(channels, 2*channels),
       # nn.ReLU(),
       # nn.Dropout(0.1),
       # nn.Linear(2*channels, len(self.horizons)*self.out_dim),)


    def forward(self, x):
        B, T, F = x.shape
        assert T == self.Tc, f"Expected Tc={self.Tc}, got {T}"
        assert F == self.in_dim, f"Expected in_dim={self.in_dim}, got {F}"

        x_proj = self.input_proj(x)      # [B, Tc, C]
        x_proj = x_proj.permute(0, 2, 1) # [B, C, Tc]

        h = self.tcn(x_proj)             # [B, C, Tc]
        h_last = h[:, :, -1]             # [B, C]

        out = self.head(h_last)          # [B, H*out_dim]
        out = out.view(B, len(self.horizons), self.out_dim)
        
        phi_mom = out[..., 3:]   # [B,H,5]

        # Student flux from phi moments (per horizon)
        # flatten H dimension -> apply -> reshape back
        sf_in = phi_mom.reshape(B * len(self.horizons), self.out_dim - 3)
        sf_out = self.student_flux_head(sf_in)  # [B*H,3]
        student_flux = sf_out.view(B, len(self.horizons), 3)  # [B,H,3]

        # Return both
        return {"y": out, "student_flux": student_flux}

        
