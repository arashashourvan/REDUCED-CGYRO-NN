"""
reduced_tcn_dataset.py

Builds a reduced dataset for the TCN-based phi->flux model.

Outputs per horizon (8 dims):
  [Qi, Qe, Gamma, I, Mn2, Mkr2, Re(phi_zonal_avg), Im(phi_zonal_avg)]
"""

import os
import numpy as np
from torch.utils.data import Dataset

from cgyro_parser import parse_input_cgyro, get_magnetic_shear, get_base_ky


class SimpleDS(Dataset):
    def __init__(self, X, Y, y_mean, y_std):
        self.X = X.astype(np.float32)
        self.Y = Y.astype(np.float32)
        self.y_mean = y_mean.astype(np.float32)
        self.y_std = y_std.astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]


def compute_dyn_features_and_targets(phi, flux, params):
    """Compute dynamic reduced features and per-time targets.

    Dynamic features per time (5):
      [Re phi_zonal_avg, Im phi_zonal_avg, I, M_n2, M_kr2]

    Targets per time (8):
      [Qi, Qe, Gamma, I, M_n2, M_kr2, Re phi_zonal_avg, Im phi_zonal_avg]
    """
    T, Nr, Ntheta, Ntor, _ = phi.shape

    theta_mid = Ntheta // 2
    phi_mid = phi[:, :, theta_mid, :, 0] + 1j * phi[:, :, theta_mid, :, 1]  # [T,Nr,Ntor]

    phi_zonal = phi_mid[:, :, 0]     # [T, Nr]
    phi_turb  = phi_mid[:, :, 1:]    # [T, Nr, Ntor-1]

    #phi_zonal_avg = phi_zonal.mean(axis=1)  # [T]
    
    abs2_Z = np.abs(phi_zonal) ** 2 
    Iz= abs2_Z.sum(axis=1)  # [T]
  

    abs2 = np.abs(phi_turb) ** 2           # [T, Nr, Ntor-1]
    I = abs2.sum(axis=(1, 2))             # [T]

    n_idx = np.arange(1, Ntor, dtype=np.float32)
    n2 = n_idx ** 2
    M_n2 = (abs2 * n2[None, None, :]).sum(axis=(1, 2))  # [T]
    M_n2 = M_n2/(I+1e-12) 

    n4 = n_idx ** 4
    M_n4 = (abs2 * n4[None, None, :]).sum(axis=(1, 2))  # [T]
    M_n4 = M_n4/(I+1e-12)



    box_size = float(params.get("BOX_SIZE"))
    s   = float(get_magnetic_shear(params))
    ky0 = float(get_base_ky(params))
    length = abs(box_size / (s * ky0))

    r_idx = np.arange(Nr, dtype=np.float32)
    k_r = (r_idx - Nr / 2.0) * (2.0 * np.pi / length)
    kr2 = k_r ** 2

    M_kr2 = (abs2 * kr2[None, :, None]).sum(axis=(1, 2))  # [T]
    M_kr2 = M_kr2/(I+1e-12)
    phi_zonal_M2 = (abs2_Z*kr2[None, :]).sum(axis=1)  # [T]
    phi_Z_M2 = phi_zonal_M2/(Iz+1e-12) 
      
    F_dyn = np.stack(
        [
            Iz,
            phi_Z_M2,
            I,
            M_n2,
            M_kr2,
        ],
        axis=-1,
    )  # [T,5]

    Qi = flux[:, 0]
    Qe = flux[:, 1]
    Gam = flux[:, 2]
    Y_t = np.stack(
        [
            Qi,
            Qe,
            Gam,
            I,
            M_n2,
            M_kr2,
            Iz,
            phi_Z_M2,
        ],
        axis=-1,
    )  # [T,8]

    eq_keys = sorted([k for k, v in params.items() if isinstance(v, (int, float))])
    return F_dyn, Y_t, eq_keys


def build_datasets_reduced(
    data_path,
    Tc,
    horizons,
    split=(0.6, 0.2, 0.2),
    seed=0,
    time_split=False,
):
    rng = np.random.RandomState(seed)

    data = np.load(data_path)
    phi  = data["phi"]
    flux = data["flux"]

    cgyro_path = os.path.join(os.path.dirname(data_path), "input.cgyro")
    params = parse_input_cgyro(cgyro_path)

    F_dyn, Y_t, eq_keys = compute_dyn_features_and_targets(phi, flux, params)
    T_tot = F_dyn.shape[0]

    eq_vec = np.array([float(params[k]) for k in eq_keys], dtype=np.float32)
    F_eq_t = np.repeat(eq_vec[None, :], T_tot, axis=0)
    F = np.concatenate([F_dyn, F_eq_t], axis=-1)  # [T,Ftot]
    Ftot = F.shape[1]

    Hs = list(horizons)
    max_H = max(Hs)

    X_list, Y_list = [], []
    for t0 in range(T_tot - Tc - max_H):
        t_start = t0
        t_end   = t0 + Tc

        X_list.append(F[t_start:t_end])

        ys_h = []
        for H in Hs:
            t_target = t_end + H - 1
            ys_h.append(Y_t[t_target])
        Y_list.append(np.stack(ys_h, axis=0))

    X = np.stack(X_list, axis=0)
    Y = np.stack(Y_list, axis=0)   # [N,H,8]

    N = X.shape[0]
    i1 = int(split[0] * N)
    i2 = int((split[0] + split[1]) * N)

    if time_split:
        idx = np.arange(N)
    else:
        idx = rng.permutation(N)

    i_tr, i_va, i_te = idx[:i1], idx[i1:i2], idx[i2:]

    Xtr, Ytr = X[i_tr], Y[i_tr]
    Xva, Yva = X[i_va], Y[i_va]
    Xte, Yte = X[i_te], Y[i_te]

    y_mean = Ytr.mean(axis=(0, 1), keepdims=True)
    y_std  = Ytr.std(axis=(0, 1), keepdims=True) + 1e-8
    y_std  = np.maximum(y_std, 1e-2)   # <-- clamp

    Ytr_n = (Ytr - y_mean) / y_std
    Yva_n = (Yva - y_mean) / y_std
    Yte_n = (Yte - y_mean) / y_std

    ds_tr = SimpleDS(Xtr, Ytr_n, y_mean, y_std)
    ds_va = SimpleDS(Xva, Yva_n, y_mean, y_std)
    ds_te = SimpleDS(Xte, Yte_n, y_mean, y_std)

    ds_tr.eq_keys = eq_keys
    ds_va.eq_keys = eq_keys
    ds_te.eq_keys = eq_keys

    return ds_tr, ds_va, ds_te
