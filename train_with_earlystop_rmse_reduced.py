#!/usr/bin/env python3
"""
train_with_earlystop_rmse_reduced.py
------------------------------------
Training runner for the *reduced* causal-TCN phi->flux model.

This script:
  - Imports the reduced TCN model and dataset builder:
      * ReducedTCNPhiFlux from reduced_tcn_model.py
      * build_datasets_reduced from reduced_tcn_dataset.py
  - Wraps them under the names the generic trainer expects:
      * Phi2Flux
      * build_datasets
  - Injects them as a module called `phi2flux_3species`
  - Then imports `train_with_earlystop_rmse.py`, which runs training.

Expected NPZ format (same as deep model):
  - phi:  [T, Nr, Ntheta, Ntor, 2]   (2 = Re, Im)
  - flux: [T, 3] = (Qi, Qe, Gamma)

The reduced builder will:
  - Take outboard midplane phi
  - Compute dynamic features:
      [Re phi_zonal_avg, Im phi_zonal_avg, I, M_n2, M_kr2]
  - Append all numeric input.cgyro parameters as static features
  - Build targets per time:
      [Qi, Qe, Gamma, I, M_n2, M_kr2, Re phi_zonal_avg, Im phi_zonal_avg]
  - Construct sliding windows of length Tc and horizons H.
"""

import os
import sys
import types
import numpy as np
import torch
import torch.nn as nn

# Make sure we can import sibling modules
sys.path.append(os.path.dirname(__file__))

from reduced_tcn_dataset import build_datasets_reduced
from reduced_tcn_model import ReducedTCNPhiFlux

# Global storage for input feature dimension inferred from dataset
_IN_DIM = None


def build_datasets(data_path, Tc, horizons, split=(0.6, 0.2, 0.2), seed=0, time_split: bool = False):
    """Wrapper around build_datasets_reduced that also records input dim.

    This function has the exact signature expected by train_with_earlystop_rmse.py.
    It:
      - builds train/val/test datasets using the reduced features,
      - infers the feature dimension F from train_ds.X.shape[-1],
      - stores F in a module-global _IN_DIM for model construction.
    """
    global _IN_DIM
    ds_tr, ds_va, ds_te = build_datasets_reduced(
        data_path=data_path,
        Tc=Tc,
        horizons=horizons,
        split=split,
        seed=seed,
        time_split=time_split,
    )

    # Infer feature dimension from training dataset
    if not hasattr(ds_tr, "X"):
        raise AttributeError("Reduced dataset object has no attribute 'X'; "
                             "build_datasets_reduced is expected to return a SimpleDS with .X.")
    x0 = ds_tr.X
    if x0.ndim != 3:
        raise ValueError(f"Expected X to have shape [N, Tc, F], got {x0.shape}")
    _IN_DIM = int(x0.shape[-1])

    return ds_tr, ds_va, ds_te


class Phi2Flux(nn.Module):
    """Thin wrapper that adapts ReducedTCNPhiFlux to the trainer's expected API.

    The trainer calls:
        model = Phi2Flux(Tc=args.Tc, horizons=args.horizons, dropout=args.dropout)

    We internally construct a ReducedTCNPhiFlux with:
        - Tc from args
        - horizons from args
        - in_dim inferred earlier in build_datasets(...)
        - out_dim = 8 (Qi, Qe, Gamma, I, Mn2, Mkr2, Re(phi_z), Im(phi_z))
    """

    def __init__(self, Tc, horizons, dropout=0.0):
        super().__init__()
        if _IN_DIM is None:
            raise RuntimeError(
                "_IN_DIM is None. Expected build_datasets(...) to be called before Phi2Flux "
                "so that the input feature dimension can be inferred from the dataset."
            )

        self.core = ReducedTCNPhiFlux(
            Tc=Tc,
            horizons=horizons,
            in_dim=_IN_DIM,
            out_dim=8,
            channels=256,
            num_layers=4,
            kernel_size=3,
            dropout=dropout,
        )

    def forward(self, x):
        return self.core(x)


# ---- Inject our model + datasets under the name the trainer imports ----
shim = types.ModuleType("phi2flux_3species")
shim.Phi2Flux = Phi2Flux
shim.build_datasets = build_datasets
sys.modules["phi2flux_3species"] = shim

# ---- Now run the improved trainer (which will import phi2flux_3species) ----
import train_with_earlystop_rmse  # executes main on import
