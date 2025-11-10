# main_fairfed.py
import logging
import torch
import torch.nn as nn
import os
import numpy as np
import random
import argparse
import copy
from pathlib import Path
from typing import List, Dict, Any

from utils import set_for_logger
from dataloaders import build_dataloader
# 导入修改后的损失文件
from util.loss import DiceLoss, JointLoss, FairFedULoss
import torch.nn.functional as F
from nets import build_model

# ------------------------------------------------------------------
# 导入新的 FairFed-U (SBC+UFT) 模块
# ------------------------------------------------------------------
# (删除旧的 FedIGMS 导入)
# from aggregator_mixed_sim import MixedSimAggregator
from util.server_sbc_uft import SBCUFTServer
from util.client_regularizers import UncertaintyTax, extract_client_subspace
# ------------------------------------------------------------------


# (get_client_features 函数被删除，因为它特定于旧的 FedIGMS)

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0, help="Random seed")
    
    parser.add_argument('--data_root', type=str, required=False, 
                        default="E:/A_Study_Materials/Dataset/Prostate", 
                        help="Data directory (指向 fundus 或 prostate 的 .npy 文件夹)")
    
    parser.add_argument('--dataset', type=str, default='prostate', 
                        help="Dataset type: 'fundus' (4 站点) 或 'prostate' (6 站点)")
    
    # 强制使用 unet_pro，因为 FairFed-U SBC 需要 z 特征
    parser.add_argument('--model', type=str, default='unet_pro', 
                        help='Model type (unet or unet_pro). FairFed-U SBC requires unet_pro.')

    parser.add_argument('--rounds', type=int, default=200, help='number of maximum communication round')
    parser.add_argument('--epochs', type=int, default=1, help='number of local epochs')
    parser.add_argument('--device', type=str, default='cuda:0', help='The device to run the program')

    parser.add_argument('--log_dir', type=str, required=False, default="./logs/", help='Log directory path')
    parser.add_argument('--save_dir', type=str, required=False, default="./weights/", help='Log directory path')

    parser.add_argument('--lr', type=float, default=1e-3, help='learning rate (default: 0.1)')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help="L2 regularization strength")
    parser.add_argument('--batch-size', type=int, default=8, help='input batch size for training (default: 64)')
    parser.add_argument('--experiment', type=str, default='experiment-1', help='Experiment name')

    parser.add_argument('--test_step', type=int, default=1)
    
    parser.add_argument('--dropout_rate', type=float, default=0.2, help='Dropout rate for the model (if unet_pro)')

    # 添加新的 FairFed-U (SBC+UFT) 参数
    # ------------------------------------------------------------------
    parser.add_argument('--lambda_uft', type=float, default=0.1, 
                        help='Weight for the UFT regularizer (lambda_2 in paper)')
    parser.add_argument('--sbc_B', type=float, default=16.0, 
                        help='Subspace Budget Cap (B) for SBC')
    parser.add_argument('--uft_beta_u', type=float, default=1.0, 
                        help='Uncertainty tax coefficient (beta_u) for UFT')
    parser.add_argument('--sbc_topk', type=int, default=16, 
                        help='Subspace dimension (k) for SBC')
    
    parser.add_argument('--sim_start_round', type=int, default=5, 
                        help='Round to start using FairFed-U aggregation (use FedAvg before)')
    # ------------------------------------------------------------------

    args = parser.parse_args()
    return args

def communication(server_model, models, client_weights):
    """ 
    标准 FedAvg 聚合 (参数聚合，非增量)
    注意: server_sbc_uft.py 中的 aggregate_params 是增量聚合，
    为简单起见，我们保持原始 main.py 中的参数聚合。
    """
    with torch.no_grad():
        device = next(server_model.parameters()).device
        if not isinstance(client_weights, torch.Tensor):
            client_weights = torch.tensor(client_weights, dtype=torch.float32, device=device)
        else:
            client_weights = client_weights.to(device)
            
        # 确保权重总和为 1
        if not torch.isclose(client_weights.sum(), torch.tensor(1.0)):
             logging.warning(f"Client weights do not sum to 1. Sum={client_weights.sum()}. Normalizing.")
             client_weights = client_weights / client_weights.sum()

        for key in server_model.state_dict().keys():
            # 跳过非模型参数 (例如 bn 的 num_batches_tracked)
            if 'num_batches_tracked' in key:
                continue
                
            temp = torch.zeros_like(server_model.state_dict()[key], dtype=torch.float32, device=device)
            for client_idx in range(len(client_weights)):
                temp += client_weights[client_idx] * models[client_idx].state_dict()[key].to(device)
            
            # 复制聚合后的权重
            server_model.state_dict()[key].data.copy_(temp)
            
            # (可选) 同步 bn 统计数据 (如果模型使用)
            # if 'running_mean' in key or 'running_var' in key:
            #     server_model.state_dict()[key].data.copy_(temp)
            
    return server_model

def train(cid: int, 
          model: nn.Module, 
          dataloader: torch.utils.data.DataLoader, 
          device: torch.device, 
          optimizer: torch.optim.Optimizer, 
          epochs: int, 
          loss_func: FairFedULoss, # <-- 使用新的损失包装器
          global_mean_entropy: torch.Tensor # <-- 接收全局平均熵
         ) -> float:
    """
    修改后的训练函数
    返回: 该客户端在本轮训练中的平均预测熵 (U_i)
    """
    model.train()
    is_unet_pro = model.__class__.__name__ == 'UNet_pro'
    
    client_mean_entropies = [] # 存储每个 batch 的平均熵
    
    for epoch in range(epochs):
        train_acc = 0.
        loss_all = 0.
        task_loss_all = 0.
        reg_loss_all = 0.
        
        if len(dataloader) == 0:
            logging.warning(f"Client {cid} training dataloader is empty.")
            continue
            
        for x, target in dataloader:
            x = x.to(device)
            target = target.to(device)
            
            if is_unet_pro:
                output, _, _ = model(x) 
            else:
                output = model(x)
                
            optimizer.zero_grad()
            
            # --- FairFed-U 修改 ---
            # 1. 计算总损失 (L_task + lambda * R_UFT)
            loss, task_loss, reg_loss, U_i_batch = loss_func(output, target, global_mean_entropy)
            # ---------------------
            
            loss_all += loss.item()
            task_loss_all += task_loss.item()
            reg_loss_all += reg_loss.item()
            client_mean_entropies.append(U_i_batch)
            
            # (使用 DiceLoss 实例来计算评估指标)
            train_acc += DiceLoss().dice_coef(output, target) # .item() 在 DiceLoss().dice_coef 内部处理
            
            loss.backward()
            optimizer.step()
        
        if len(dataloader) > 0:
            avg_loss = loss_all / len(dataloader)
            avg_task_loss = task_loss_all / len(dataloader)
            avg_reg_loss = reg_loss_all / len(dataloader)
            train_acc = train_acc / len(dataloader)
            logging.info(f'Client: [{cid}] Epoch: [{epoch}] train_acc: {train_acc:.4f} | '
                         f'L_total: {avg_loss:.4f} (L_task: {avg_task_loss:.4f} + R_UFT: {avg_reg_loss:.4f})')

    # 返回本客户端在本轮的平均熵
    if not client_mean_entropies:
        return 0.0
    return torch.stack(client_mean_entropies).mean().item()


def test(model, dataloader, device, loss_func):
    """
    测试函数 (评估)
    loss_func: 这里传入的是原始的任务损失 (例如 DiceLoss)，而非 FairFedULoss
    """
    model.eval()
    loss_all = 0
    test_acc = 0
    is_unet_pro = model.__class__.__name__ == 'UNet_pro'
    
    if len(dataloader) == 0:
        logging.warning("Test/Val dataloader is empty.")
        return 0.0, 0.0 # 返回 0 避免除零错误

    with torch.no_grad():
        for x, target in dataloader:
            x = x.to(device)
            target = target.to(device)
            if is_unet_pro:
                output, _, _ = model(x)
            else:
                output = model(x)
                
            # 使用任务损失函数计算损失
            loss = loss_func(output, target)
            loss_all += loss.item()
            # 使用 DiceLoss 实例计算评估指标
            test_acc += DiceLoss().dice_coef(output, target)
        
    acc = test_acc / len(dataloader)
    loss = loss_all / len(dataloader)
    return loss, acc

def main(args):
    set_for_logger(args)
    logging.info(args)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(args.seed)

    device = torch.device(args.device)

    # 2. 动态定义客户端列表
    if args.dataset == 'fundus':
        clients = ['site1', 'site2', 'site3', 'site4']
    elif args.dataset == 'prostate':
        clients = ['site1', 'site2', 'site3', 'site4', 'site5', 'site6']
    else:
        raise ValueError(f"Unknown client list for dataset: {args.dataset}")

    # 3. build dataset (传入 clients)
    train_dls, val_dls, test_dls, client_weight = build_dataloader(args, clients)
    
    # 基础权重 (例如，按样本量)
    client_weight_tensor = torch.tensor(client_weight, dtype=torch.float32, device=device)

    # 4. build model (传入 clients)
    local_models, global_model = build_model(args, clients, device)
    n_classes = 2 # 默认
    if args.dataset=='pmri': n_classes = 3 

    if args.model != 'unet_pro':
        logging.error("This aggregation method (FairFed-U SBC) requires 'unet_pro' model.")
        logging.error("Please set --model unet_pro")
        return

    # ------------------------------------------------------------------
    # 初始化 FairFed-U (SBC+UFT) 模块
    # ------------------------------------------------------------------
    
    # (获取 unet_pro 的 z 特征维度)
    try:
        # 假设输入 384x384，通道为 3 (unet.py 默认)
        dummy_input = torch.randn(2, 3, 384, 384).to(device) 
        _, z_dummy, _ = global_model(dummy_input)
        feat_dim = z_dummy.shape[1]
        logging.info(f"Detected feature dimension (feat_dim) = {feat_dim}")
    except Exception as e:
        logging.error(f"Could not determine feature dimension: {e}")
        # (UNet_pro (init_features=32) -> bottleneck (32*16=512) -> avg_pool(2) -> view(512*2*2=2048))
        feat_dim = 2048 
        logging.warning(f"Failed to infer feat_dim, defaulting to {feat_dim}")

    # 1. 服务器聚合器
    server_aggregator = SBCUFTServer(
        B=args.sbc_B,
        beta_u=args.uft_beta_u,
        device=device # 注意: 聚合器计算在 CPU/GPU 上
    )
    
    # 2. 客户端 UFT 正则化器
    client_regularizer = UncertaintyTax(beta_u=args.uft_beta_u).to(device)

    # 3. 任务损失 (评估用)
    # (JointLoss 包含 CE+Dice，可能更适合分割任务)
    task_loss_fn = JointLoss(n_classes=n_classes).to(device) 
    # task_loss_fn = DiceLoss().to(device) # 或者只用 DiceLoss

    # 4. 包装总损失函数 (训练用)
    loss_fun = FairFedULoss(
        task_loss_fn=task_loss_fn,
        uft_regularizer=client_regularizer,
        lambda_uft=args.lambda_uft
    ).to(device)

    # 5. 全局平均熵 (初始为0，服务器广播)
    global_mean_entropy = torch.tensor(0.0, device=device)

    logging.info(f"FairFed-U (SBC+UFT) initialized. ")
    logging.info(f"Params: lambda_uft={args.lambda_uft}, sbc_B={args.sbc_B}, uft_beta_u={args.uft_beta_u}, sbc_topk={args.sbc_topk}")
    # ------------------------------------------------------------------

    # (Optimizer)
    optimizer = []
    for id in range(len(clients)):
        optimizer.append(torch.optim.Adam(local_models[id].parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.99)))

    # (训练循环)
    best_dice = 0
    best_dice_round = 0
    best_local_dice = []

    weight_save_dir = os.path.join(args.save_dir, args.experiment)
    Path(weight_save_dir).mkdir(parents=True, exist_ok=True)
    logging.info('checkpoint will be saved at {}'.format(weight_save_dir))

    
    for r in range(args.rounds):

        logging.info('-------- Commnication Round: %3d --------'%r)
        
        # 存储客户端上报的 E_i 和 U_i
        client_reports: List[Dict[str, Any]] = []
        # (FedAvg 需要 deepcopy，这里我们假设客户端从 global_model 开始)
        temp_locals = copy.deepcopy(local_models) # 用于聚合

        # 1. 本地训练 (并收集 U_i)
        for idx, client in enumerate(clients):
            # 客户端模型从上一轮的全局模型开始
            local_models[idx].load_state_dict(global_model.state_dict())
            
            # 训练，并获取客户端的平均熵 U_i
            client_mean_U_i = train(
                idx, 
                local_models[idx], 
                train_dls[idx], 
                device, 
                optimizer[idx], 
                args.epochs, 
                loss_fun, 
                global_mean_entropy # 传入上一轮的全局平均熵
            )
            
            # 训练后，客户端计算子空间 U_i 和能量 E_i
            # (使用训练集来计算子空间，如 FairFed-U 论文所述)
            logging.info(f"Client {idx}: Extracting subspace (k={args.sbc_topk})...")
            
            # 定义特征提取器 (从 UNet_pro 中提取 'z')
            def feature_extractor_fn(batch_data):
                # dataloader 返回 (x, target)
                x_batch, _ = batch_data
                x_batch = x_batch.to(device)
                with torch.no_grad():
                    # 使用 *训练后* 的本地模型
                    _, z_batch, _ = local_models[idx](x_batch) 
                return z_batch # [B, D]

            U_i, E_i = extract_client_subspace(
                feature_extractor_fn,
                train_dls[idx], # 使用训练数据加载器
                topk=args.sbc_topk,
                device=device
            )
            logging.info(f"Client {idx}: E_i={E_i:.4f}, U_i={client_mean_U_i:.4f}")

            # 存储报告
            client_reports.append({
                "U_subspace": U_i.cpu(), # 存储 U (用于统计)
                "E_energy": E_i,       # 存储 E_i (用于SBC)
                "U_entropy": client_mean_U_i # 存储 U_i (用于UFT)
            })
            
            # 准备聚合 (使用训练后的模型)
            temp_locals[idx].load_state_dict(local_models[idx].state_dict())

        
        # 3. 服务器聚合
        aggr_weights = None
        
        if r >= args.sim_start_round:
            logging.info('Calculating FairFed-U (SBC+UFT) weights...')
            
            # 3a. 从报告中提取 E_list 和 U_entropy_list
            E_list = [r['E_energy'] for r in client_reports]
            U_entropy_list = [r['U_entropy'] for r in client_reports]
            U_list = [r['U_subspace'] for r in client_reports]
            
            if not E_list or not U_entropy_list:
                logging.warning("Client reports are empty. Falling back to FedAvg.")
                aggr_weights = client_weight_tensor
            else:
                # 3b. 计算 FairFed-U 权重
                aggr_weights, stats = server_aggregator.compute_weights(
                    U_list, 
                    E_list, 
                    U_entropy_list, 
                    client_weight # 传入基础权重 (list of floats)
                )
                aggr_weights = aggr_weights.to(device)
                logging.info(f"Aggregator Weights: {[f'{w:.4f}' for w in aggr_weights.cpu().numpy()]}")
                logging.info(f"Stats (rho): {[f'{rho:.4f}' for rho in stats['rho'].cpu().numpy()]}")
                logging.info(f"Stats (tau): {[f'{tau:.4f}' for tau in stats['tau'].cpu().numpy()]}")
            
            # 3c. 更新下一轮的全局平均熵
            global_mean_entropy = server_aggregator.prev_mean_entropy.to(device)
            logging.info(f'New Global Mean Entropy (for Rnd {r+1}): {global_mean_entropy.item():.4f}')

        else: 
            # 3d. 早期轮次使用 FedAvg
            logging.info('Using standard FedAvg aggregation (pre-start round).')
            aggr_weights = client_weight_tensor
            
            # (仍然需要计算下一轮的全局平均熵)
            U_entropy_list = [r.get('U_entropy', 0.0) for r in client_reports]
            if U_entropy_list:
                global_mean_entropy = torch.tensor(np.mean(U_entropy_list), device=device)
            logging.info(f'New Global Mean Entropy (for Rnd {r+1}): {global_mean_entropy.item():.4f}')

        
        # 3e. 执行聚合 (使用 temp_locals，即训练后的模型)
        communication(global_model, temp_locals, aggr_weights)

        # 4. 分发全局模型 (已在下一轮训练开始时完成)
        # (global_w = global_model.state_dict())
        # (for idx, client in enumerate(clients):)
        # (    local_models[idx].load_state_dict(global_w))


        if r % args.test_step == 0:
            # 5. 测试 (使用 *聚合后* 的全局模型)
            avg_loss = []
            avg_dice = []
            logging.info(f"--- Testing Global Model (Round {r}) ---")
            
            for idx, client in enumerate(clients):
                # 将聚合后的全局模型加载到本地模型槽中进行测试
                local_models[idx].load_state_dict(global_model.state_dict())
                
                # 使用 *任务损失* (task_loss_fn) 进行评估
                loss, dice = test(local_models[idx], test_dls[idx], device, task_loss_fn)

                logging.info('Client: %s  test_loss:  %f   test_acc:  %f '%(client, loss, dice))
                avg_dice.append(dice)
                avg_loss.append(loss)

            avg_dice_v = sum(avg_dice) / len(avg_dice) if len(avg_dice) > 0 else 0
            avg_loss_v = sum(avg_loss) / len(avg_loss) if len(avg_loss) > 0 else 0
            
            logging.info('Round: [%d]  avg_test_loss: %f avg_test_acc: %f std_test_acc: %f'%(r, avg_loss_v, avg_dice_v, np.std(np.array(avg_dice))))

            # (删除旧的 alpha 更新逻辑)

            # 7. 保存最佳模型
            if best_dice < avg_dice_v:
                best_dice = avg_dice_v
                best_dice_round = r
                best_local_dice = avg_dice

                weight_save_path = os.path.join(weight_save_dir, 'best.pth')
                torch.save(global_model.state_dict(), weight_save_path)
            

    logging.info('-------- Training complete --------')
    logging.info('Best avg dice score %f at round %d '%( best_dice, best_dice_round))
    for idx, client in enumerate(clients):
        logging.info('Client: %s  best_test_acc (at round %d):  %f '%(client, best_dice_round, best_local_dice[idx] if idx < len(best_local_dice) else 0.0))


if __name__ == '__main__':
    args = get_args()
    main(args)