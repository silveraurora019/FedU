# -*- coding: utf-8 -*-
from __future__ import annotations
import torch
import torch.nn as nn
from typing import Callable, Tuple, Dict, Any
# 确保 utils_spd 在同一个 fairness 包中
from .utils_spd import project_topk_basis, subspace_energy

class UncertaintyTax(nn.Module):
    """
    机会均等 '不确定性税'（UFT）：基于预测分布的熵，惩罚与全局均值的偏离
    R_UFT = exp(beta_u * U_i) * | U_i - U_bar |
    """
    def __init__(self, beta_u: float = 1.0, reduction: str = "mean"):
        super().__init__()
        self.beta_u = beta_u
        assert reduction in ("mean", "sum")
        self.reduction = reduction

    @staticmethod
    @torch.no_grad()
    def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
        """
        对每个样本计算类别熵：H(p) = - sum p log p
        logits: [B, C, ...]（除C外其余维会展平）
        return: scalar 熵均值
        """
        if logits.dim() > 2:
            B = logits.shape[0]; C = logits.shape[1]
            logits = logits.view(B, C, -1).permute(0, 2, 1).reshape(-1, C)
        # 防止 log(0)
        p = torch.softmax(logits, dim=1).clamp_min(1e-12)
        H = (-p * p.log()).sum(dim=1)  # [B'] 样本熵
        
        # 处理可能的 NaN (如果 p 仍然接近0)
        if torch.isnan(H).any():
            return torch.tensor(0.0, device=logits.device)
            
        return H.mean()

    def forward(self, logits: torch.Tensor, U_bar: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        logits: 本地前向输出
        U_bar: 全局/本轮的 '平均熵'（服务器广播或上一轮统计）
        return: (R_uft, U_i)
        """
        U_i = self.entropy_from_logits(logits)
        
        # .detach() 确保 U_i 不会引入二阶梯度
        tau_i = torch.exp(self.beta_u * U_i.detach())
        
        # U_bar 可能是从服务器传来，确保在同一设备
        if U_bar.device != U_i.device:
            U_bar = U_bar.to(U_i.device)
            
        R = tau_i * torch.abs(U_i - U_bar.detach())
        
        # R_uft 是损失, U_i.detach() 用于报告
        return R, U_i.detach()

@torch.no_grad()
def extract_client_subspace(
    feature_extractor: Callable[[Any], torch.Tensor],
    sample_iter: Any, # Dataloader
    topk: int,
    device: str = "cpu",
    max_batches: int = 10
) -> Tuple[torch.Tensor, float]:
    """
    从客户端数据抽样提取 '子空间基' U_i 及能量 E_i
    feature_extractor: 输入一个 batch (x, y) -> 返回 [B, D] 的层特征
    sample_iter: 可迭代数据（DataLoader）
    topk: 子空间维度 k
    return: (U_i [D,k], E_i)
    """
    feats_list = []
    cnt = 0
    if len(sample_iter) == 0:
        # 如果dataloader为空，返回空值
        return torch.empty(0, topk, device=device), 0.0
        
    for batch in sample_iter:
        try:
            # 假设 feature_extractor 知道如何处理 batch
            # (例如，如果 batch 是 (x,y)，它应该只使用 x)
            F = feature_extractor(batch).to(device)  # [B, D]
            if F.dim() == 2 and F.shape[0] > 0: # 确保特征有效
                feats_list.append(F)
            else:
                continue
        except Exception as e:
            # 捕获在特征提取期间可能发生的错误 (例如空批次)
            print(f"Warning: Error during feature extraction in extract_client_subspace: {e}")
            continue
            
        cnt += 1
        if cnt >= max_batches:
            break
            
    if not feats_list:
        # 如果没有提取到特征
        return torch.empty(0, topk, device=device), 0.0

    feats = torch.cat(feats_list, dim=0)  # [N, D]
    
    # 确保有足够的样本
    if feats.shape[0] < topk:
        return torch.empty(feats.shape[1], topk, device=device), 0.0
        
    U = project_topk_basis(feats, k=topk)  # [D, k]
    E = float(subspace_energy(U))          # 标量能量
    return U, E