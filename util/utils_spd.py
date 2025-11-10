# -*- coding: utf-8 -*-
from __future__ import annotations
import torch
import torch.nn.functional as F

@torch.no_grad()
def cov_spd(feats: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    """
    计算数值稳定的协方差矩阵（SPD）
    feats: [N, D]
    return: C [D, D], SPD
    """
    X = feats - feats.mean(dim=0, keepdim=True)
    C = (X.T @ X) / max(X.shape[0] - 1, 1)
    C = 0.5 * (C + C.T) + eps * torch.eye(C.shape[0], device=C.device)
    return C

@torch.no_grad()
def logm_spd(A: torch.Tensor, eps: float = 1e-10) -> torch.Tensor:
    """
    SPD 矩阵的对数映射（对称特征分解）
    """
    try:
        evals, evecs = torch.linalg.eigh(A)
    except torch.linalg.LinAlgError:
        # 备用方案：增加扰动
        A = A + eps * torch.eye(A.shape[0], device=A.device)
        evals, evecs = torch.linalg.eigh(A)
        
    evals = torch.clamp(evals, min=eps)
    return (evecs @ torch.diag(torch.log(evals)) @ evecs.T)

@torch.no_grad()
def rad_distance_from_feats(X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
    """
    用 Log-Euclidean 在协方差上计算 RAD 距离
    """
    Cx = cov_spd(X); Cy = cov_spd(Y)
    Lx = logm_spd(Cx); Ly = logm_spd(Cy)
    return torch.linalg.norm(Lx - Ly, ord="fro")

@torch.no_grad()
def rad_similarity_from_feats(X: torch.Tensor, Y: torch.Tensor, gamma: float = 1.0) -> torch.Tensor:
    """
    距离 -> 相似度：exp(-gamma * d)
    """
    d = rad_distance_from_feats(X, Y)
    return torch.exp(-gamma * d)

@torch.no_grad()
def project_topk_basis(feats: torch.Tensor, k: int) -> torch.Tensor:
    """
    提取特征的前 k 个主方向基 U: [D, k]
    用于 SBC 子空间与能量谱计算
    """
    # 对样本维中心化后做 SVD（等价 PCA）
    X = feats - feats.mean(dim=0, keepdim=True)
    
    # 确保 X 有效
    if X.numel() == 0 or X.shape[0] <= 1:
        return torch.empty(feats.shape[1], k, device=feats.device)
        
    try:
        # 直接在样本维做SVD，取右奇异向量为特征方向
        # Vh 是 [k, D] 或 [N, D]
        _, _, Vh = torch.linalg.svd(X, full_matrices=False)
        
        # Vh (V transpose) 的行是特征向量
        # U 应该是 [D, k]
        U = Vh[:k].T.contiguous()  # [D, k]
        
        if U.shape[1] < k:
             # 如果样本数 < k，SVD 结果可能不足 k 维
             pad_width = k - U.shape[1]
             U = F.pad(U, (0, pad_width), "constant", 0)
             
        return U
        
    except torch.linalg.LinAlgError:
        # SVD 失败
        return torch.empty(feats.shape[1], k, device=feats.device)


@torch.no_grad()
def subspace_energy(U: torch.Tensor) -> torch.Tensor:
    """
    子空间能量谱：||U^T U||_F^2
    若 U 列正交则等于 k；在数值误差/近似下用于预算帽
    """
    if U.numel() == 0:
        return torch.tensor(0.0)
    # 确保 U 是 [D, k]
    if U.dim() != 2:
        return torch.tensor(0.0)
        
    return torch.norm(U.T @ U, p='fro')**2