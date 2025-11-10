# -*- coding: utf-8 -*-
from __future__ import annotations
import torch
import numpy as np
from typing import List, Tuple, Dict
# 确保 utils_spd 在同一个 fairness 包中
from .utils_spd import cov_spd, logm_spd  # 若需要在服务器侧检查 SPD 结构
# (rad_similarity_from_feats 不再需要)
# from fairness.utils_spd import rad_similarity_from_feats 

class SBCUFTServer:
    """
    服务器侧：联合 '方向子空间预算帽 + 不确定性税' 的权重与聚合
    - SBC:
        * 对齐项（可选，在此用简化的能量一致性）
        * 预算帽：E_i = ||U_i^T U_i||_F^2，不超过 B
        * 以 ρ_i = E_i / B 衡量 '预算使用率'
    - UFT:
        * 不确定性 U_i（客户端上报平均熵或由服务器近似估计）
        * 税 τ_i = exp(beta_u * U_i)
    - 权重:
        w_i ∝ (1 + ρ_i)^(-1) * (1 + τ_i)^(-1) * base_i
      其中 base_i 可为样本量占比或其它基权重
    """

    def __init__(
        self,
        B: float = 16.0,          # 子空间预算（例如 k 的数量级）
        beta_u: float = 1.0,      # 不确定性税放大系数（需与客户端一致）
        clamp_small: float = 1e-8,
        device: str = "cpu"
    ):
        self.B = float(B)
        self.beta_u = float(beta_u)
        self.eps = float(clamp_small)
        self.device = device
        # 存储上一轮的平均熵，用于广播
        self.prev_mean_entropy = torch.tensor(0.0, device=device) 

    @staticmethod
    def normalize(v: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
        s = v.sum()
        # 如果所有权重都为0，则退化为均匀权重
        if s < eps:
            return torch.full_like(v, 1.0 / v.shape[0])
        return v / (s + eps)

    def compute_weights(
        self,
        U_list: List[torch.Tensor],    # 每客户端的 U_i: [D,k] (用于统计)
        E_list: List[float],           # 每客户端的 E_i (能量)
        U_entropy_list: List[float],   # 每客户端的平均熵 U_i
        base_weights: List[float]      # 样本量等基权重
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        计算联合权重 w_i
        """
        M = len(E_list)
        if M == 0:
            return torch.tensor([]), {}
            
        device = self.device
        
        # 确保列表不为空
        E_list_safe = E_list if E_list else [0.0] * M
        U_entropy_list_safe = U_entropy_list if U_entropy_list else [0.0] * M
        base_weights_safe = base_weights if base_weights else [1.0/M] * M

        E = torch.tensor(E_list_safe, dtype=torch.float32, device=device)  # [M]
        Ue = torch.tensor(U_entropy_list_safe, dtype=torch.float32, device=device)  # [M]
        base = torch.tensor(base_weights_safe, dtype=torch.float32, device=device)  # [M]

        # SBC: 预算使用率 ρ_i
        rho = E / max(self.B, self.eps)  # [M]
        # UFT: 税 τ_i
        tau = torch.exp(self.beta_u * Ue)  # [M]

        # 联合权重（乘式）
        # 裁剪 rho 和 tau，防止极端值 (例如 E=0 或 Ue=-inf 导致权重为1)
        rho = torch.clamp(rho, min=0.0)
        tau = torch.clamp(tau, min=0.0)

        w_raw = base * (1.0 / (1.0 + rho)) * (1.0 / (1.0 + tau))  # [M]
        w = self.normalize(w_raw, eps=self.eps)

        stats = {
            "rho": rho.detach(),
            "tau": tau.detach(),
            "weights_raw": w_raw.detach(),
            "weights": w.detach(),
            "E": E.detach(),
            "Ue": Ue.detach()
        }
        
        # 记录与广播用的平均熵
        if Ue.numel() > 0:
            self.prev_mean_entropy = Ue.mean().detach()
        else:
            self.prev_mean_entropy = torch.tensor(0.0, device=device)
            
        return w, stats

    @torch.no_grad()
    def aggregate_params(
        self,
        global_model_params: List[torch.Tensor], # 全局模型参数
        client_deltas: List[List[torch.Tensor]], # 各客户端参数增量 Δw_i (非展平)
        weights: torch.Tensor
    ) -> List[torch.Tensor]:
        """
        按 w_i 聚合参数增量 (增量聚合方式)
        返回: 新的全局模型参数
        """
        if not client_deltas:
            return global_model_params
            
        # 确保权重在正确的设备上
        weights = weights.to(global_model_params[0].device)
        
        # 初始化聚合增量
        agg_delta = [torch.zeros_like(p) for p in global_model_params]
        
        for client_idx, delta in enumerate(client_deltas):
            w_i = weights[client_idx]
            for p_agg, p_delta in zip(agg_delta, delta):
                p_agg.add_(p_delta, alpha=w_i)
                
        # 应用聚合增量到全局模型
        new_global_params = []
        for p_global, p_delta in zip(global_model_params, agg_delta):
            new_global_params.append(p_global + p_delta)
            
        return new_global_params

    # ----（可选）对齐项近似：若需要更强的跨客户端子空间对齐正则，可在此返回额外的诊断信息----
    @torch.no_grad()
    def subspace_alignment_score(self, U_list: List[torch.Tensor]) -> torch.Tensor:
        """
        简单对齐分数：平均 ||U_i U_i^T - U_j U_j^T||_F
        仅用于日志/诊断，不参与梯度
        """
        M = len(U_list)
        if M <= 1:
            return torch.tensor(0.0, device=self.device)
        
        # 过滤掉空的 U
        valid_U_list = [U.to(self.device) for U in U_list if U.numel() > 0 and U.dim() == 2]
        M_valid = len(valid_U_list)
        if M_valid <= 1:
            return torch.tensor(0.0, device=self.device)

        S = 0.0
        cnt = 0
        for i in range(M_valid):
            # 确保 U_i 在 CPU/GPU 上
            Pi = valid_U_list[i] @ valid_U_list[i].T  # [D,D]
            for j in range(i+1, M_valid):
                Pj = valid_U_list[j] @ valid_U_list[j].T
                S += torch.norm(Pi - Pj, p='fro')
                cnt += 1
        return S / max(1, cnt)