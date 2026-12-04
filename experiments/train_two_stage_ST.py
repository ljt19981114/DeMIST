from __future__ import division

import os
import sys

# Ensure project root is on sys.path for absolute imports
_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import random

from experiments.params_ST import get_args
from utils.utils import *
from networks.kriging_with_diffusion import DeMISTWithCond
from networks.diffstg.model import DiffSTG
from networks.diffstg.graph_algo import asym_adj
import easydict
from networks.basic_structure import D_GCN
from utils.numpy_metrics import *
from utils.utils import StandardScaler, MinMaxScaler
from utils.efficiency import count_named_models, InferenceTracker, profile_callable_flops
from experiments.engine import get_missing_node_one_HOP
from utils.BCC_subgraph import get_BBC

import copy
from tqdm import tqdm
from datetime import datetime
import json


args = get_args()
rand = np.random.RandomState(args.seed)

dataset = args.dataset
stage1_model_name = "DeMISTWithCond"
model_name = "DeMISTTwoStage"


class UncertaintyHead(nn.Module):
    def __init__(self, seq_len, pred_len, hidden_size, refine_tau=0.5, gcn_order=2):
        super().__init__()
        self.seq_proj = nn.Linear(1, hidden_size)
        self.pred_proj = nn.Linear(1, hidden_size)
        self.refine_tau = refine_tau
        self.gcn1 = D_GCN(seq_len, hidden_size, gcn_order, activation='relu')
        self.gcn2 = D_GCN(hidden_size, seq_len, gcn_order, activation='linear')
        self.loss_estimation = nn.Sequential(
            nn.Linear(2 * hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, 1),
            nn.Softplus(),
        )

    def forward(self, x_enc, x_pred, A_q, A_h):
        # x_enc/x_pred: (b, s, n)
        x_enc = x_enc.permute(0, 2, 1)
        x_enc = self.gcn1(x_enc, A_q, A_h)
        x_enc = self.gcn2(x_enc, A_q, A_h)
        x_enc = x_enc.unsqueeze(-1)
        x_pred = x_pred.permute(0, 2, 1).unsqueeze(-1)
        x_enc = self.seq_proj(x_enc)
        x_pred = self.pred_proj(x_pred)
        loss_estimated = self.loss_estimation(torch.cat([x_enc, x_pred], dim=-1))
        pred_err = loss_estimated.squeeze(-1).permute(0, 2, 1)
        center = pred_err.mean()
        scale = pred_err.std().clamp(min=1e-6)
        refined_mask = torch.sigmoid((pred_err - center) / scale / self.refine_tau)

        # alpha = alpha.repeat(1, time_len, 1)
        # lambda_u = 0.3
        # refined_mask = 1.0 + lambda_u * (2.0 * alpha - 1.0)

        return pred_err, refined_mask

partition = args.partition
device = torch.device(args.device)
batch_size = args.batch_size
missing_rate = args.virtual_node_rate

max_iter = args.epochs
stage1_epochs = args.stage1_epochs if args.stage1_epochs is not None else max_iter
stage2_epochs = args.stage2_epochs if args.stage2_epochs is not None else max_iter
learning_rate = args.learning_rate
early_stop = 300
clip = args.clip
num_run = args.num_run

eta = args.eta


def calculate_degree_statistics(adj_matrix):
    n = len(adj_matrix)
    np.fill_diagonal(adj_matrix, 0)
    is_symmetric = np.allclose(adj_matrix, adj_matrix.T, atol=1e-8)
    if is_symmetric:
        degrees = np.sum(adj_matrix != 0, axis=1)
    else:
        out_degrees = np.sum(adj_matrix != 0, axis=1)
        in_degrees = np.sum(adj_matrix != 0, axis=0)
        degrees = out_degrees + in_degrees
    avg_degree = np.mean(degrees)
    max_degree = np.max(degrees)
    min_degree = np.min(degrees)
    degree_variance = np.var(degrees)
    degree_std = np.std(degrees)
    e_div_nlogn = sum(degrees) / (n * np.log(n))
    return avg_degree, max_degree, min_degree, degree_variance, degree_std, e_div_nlogn


def _build_supports_tensor(a_dynamic_np):
    a1 = asym_adj(a_dynamic_np)
    a2 = asym_adj(a_dynamic_np.T)
    a1_t = torch.from_numpy(np.asarray(a1)).to(device)
    a2_t = torch.from_numpy(np.asarray(a2)).to(device)
    return torch.stack([a1_t, a2_t], dim=0)


def _stage2_mm_cond_enabled(cond_ctx):
    return (cond_ctx is not None) and (not getattr(args, "disable_stage2_mm_cond", False))


def _encode_stage1_test(stage1, T_inputs, local_node, A_q2, A_h2, A_s, khop_index, unknow_set, bcc_ctx,
                        cond_ctx=None, return_imputation=False, return_query_state=False):
    multimodal_embed = None
    if getattr(args, "use_mm_qformer_sdgs", False) and cond_ctx is not None:
        multimodal_embed = cond_ctx["node_embed_full"].unsqueeze(0).repeat(T_inputs.size(0), 1, 1)
    return stage1.encode(
        T_inputs, local_node, A_q2, A_h2, A_s,
        khop_index, list(unknow_set),
        bcc_ctx["notMap_full"],
        bcc_ctx["positive_select_full"],
        bcc_ctx["negative_select_full"],
        return_imputation=return_imputation,
        return_query_state=return_query_state,
        multimodal_embed=multimodal_embed,
    )


def test_two_stage(stage1, diffusion, uncertainty_head, unknow_set, test_set, A_s, Missing0, device, scaler_test, dataset,
                   bcc_ctx=None, cond_ctx=None,
                   sample_num=50, sample_agg="mean", use_ddim=False, ddim_eta=0.0,
                   record_efficiency=False):
    test_data = test_set
    unknow_set = set(unknow_set)
    time_dim = stage1.time_window
    test_omask = np.ones(test_data.shape)

    if Missing0:
        test_omask[test_data == 0] = 0

    test_inputs = (test_data * test_omask).astype('float32')
    test_inputs_s = test_inputs

    missing_index = np.ones(np.shape(test_data))
    missing_index[:, list(unknow_set)] = 0
    missing_index_s = missing_index

    o = np.zeros([test_data.shape[0] // time_dim * time_dim, test_inputs_s.shape[1]])

    supports_full = torch.stack([
        torch.from_numpy(np.asarray(asym_adj(A_s))).to(device),
        torch.from_numpy(np.asarray(asym_adj(A_s.T))).to(device),
    ], dim=0)
    num_windows = test_data.shape[0] // time_dim
    tracker = InferenceTracker(device, warmup_steps=1 if record_efficiency and num_windows > 1 else 0) if record_efficiency else None
    if tracker is not None:
        tracker.reset_memory()
    first_batch = None
    for i in range(0, test_data.shape[0] // time_dim * time_dim, time_dim):
        inputs = test_inputs_s[i:i + time_dim, :]
        missing_inputs = missing_index_s[i:i + time_dim, :]
        T_inputs = inputs * missing_inputs

        T_inputs = np.expand_dims(T_inputs, axis=0)
        T_inputs = torch.from_numpy(T_inputs.astype('float32')).to(device)

        A_q2 = torch.from_numpy((calculate_random_walk_matrix(A_s).T).astype('float32')).to(device)
        A_h2 = torch.from_numpy((calculate_random_walk_matrix(A_s.T).T).astype('float32')).to(device)

        khop_list = [0 for _ in range(0, A_s.shape[0])]
        khop = get_missing_node_one_HOP(khop_list, A_s, unknow_set, dataset)
        khop_index = khop
        khop = khop.bool()

        local_node = T_inputs.clone().to(device)
        local_node = local_node[:, :, khop]
        local_node = local_node.to(device)

        if first_batch is None and record_efficiency:
            first_batch = {
                "T_inputs": T_inputs.detach().clone(),
                "missing_inputs": missing_inputs.copy(),
                "test_omask_slice": test_omask[i:i + time_dim, :].copy(),
                "A_q2": A_q2.detach().clone(),
                "A_h2": A_h2.detach().clone(),
                "khop_mask": khop.detach().clone(),
                "khop_index": list(khop_index),
            }

        preds = []
        if tracker is not None:
            tracker.start()
        with torch.no_grad():
            x0_mean = _encode_stage1_test(
                stage1, T_inputs, local_node, A_q2, A_h2, A_s, khop_index, unknow_set, bcc_ctx,
                cond_ctx=cond_ctx,
            )
            cond_embed = None
            if _stage2_mm_cond_enabled(cond_ctx):
                cond_embed = cond_ctx["node_embed_full"].unsqueeze(0).repeat(T_inputs.size(0), 1, 1)
            if uncertainty_head is not None:
                _, refined_mask = uncertainty_head(T_inputs, x0_mean, A_q2, A_h2)
            else:
                refined_mask = torch.ones_like(x0_mean)
            if use_ddim:
                diffusion.set_sample_strategy("ddim_multi" if sample_num > 1 else "ddim_one")
                diffusion.set_ddim_eta(ddim_eta)
            else:
                diffusion.set_sample_strategy("ddpm")
            diffusion.set_ddim_sample_steps(args.sample_steps)
            x_masked = T_inputs.permute(0, 2, 1).unsqueeze(1)
            obs_mask = np.expand_dims((missing_inputs * test_omask[i:i + time_dim, :]).astype('float32'), axis=0)
            obs_mask = torch.from_numpy(obs_mask).to(device)
            obs_mask = obs_mask.permute(0, 2, 1).unsqueeze(1)
            x_anchor = x_masked + (1.0 - obs_mask) * x0_mean.permute(0, 2, 1).unsqueeze(1)
            state_anchor = torch.zeros_like(x_masked)
            if args.diffusion_target == "target" and hasattr(diffusion, "residual_std"):
                state_anchor = x_masked / diffusion.residual_scale.clamp(min=1e-6)
                state_anchor = (state_anchor - diffusion.residual_mean) / diffusion.residual_std.clamp(min=1e-6)
            refine_mask_stg = refined_mask.permute(0, 2, 1).unsqueeze(1)
            samples = diffusion.evaluate(
                (x_anchor, obs_mask, state_anchor, None, None, supports_full, cond_embed),
                n_samples=sample_num,
                refine_mask=refine_mask_stg,
            )
            # samples: (B, S, F, V, T)
            samples = samples[:, :, 0].permute(0, 1, 3, 2)  # (B, S, T, V)
            if hasattr(diffusion, "residual_std"):
                std = diffusion.residual_std.to(samples.device)
                mean = diffusion.residual_mean.to(samples.device)
                scale = diffusion.residual_scale.to(samples.device)
                samples = samples * std + mean
                samples = samples * scale
            if args.diffusion_target == "target":
                preds.extend([samples[:, k] for k in range(samples.size(1))])
            else:
                x0_mean_exp = x0_mean.to(samples.device).unsqueeze(1).repeat(1, samples.size(1), 1, 1)
                preds.extend([x0_mean_exp[:, k] + samples[:, k] for k in range(samples.size(1))])

        preds = torch.stack(preds, dim=0)  # [S, 1, T, N]
        if sample_agg == "median":
            imputation = preds.median(dim=0).values
        else:
            imputation = preds.mean(dim=0)
        if tracker is not None:
            tracker.stop()

        imputation = imputation.detach().cpu().numpy()
        o[i:i + time_dim, :] = imputation[0, :, :]

    truth = test_inputs_s[0:test_set.shape[0] // time_dim * time_dim]
    o[missing_index_s[0:test_set.shape[0] // time_dim * time_dim] == 1] = \
        truth[missing_index_s[0:test_set.shape[0] // time_dim * time_dim] == 1]

    truth = scaler_test.inverse_transform(truth)
    o = scaler_test.inverse_transform(o)

    test_mask = 1 - missing_index_s[0:test_set.shape[0] // time_dim * time_dim]

    if Missing0:
        test_mask[truth == 0] = 0
        o[truth == 0] = 0

    MAE = masked_mae(o, truth, test_mask)
    RMSE = masked_rmse(o, truth, test_mask)
    MAPE = masked_mape(o, truth, test_mask)
    MSE = masked_mse(o, truth, test_mask)
    R2 = masked_r2(o, truth, test_mask)
    MRE = masked_mre(o, truth, test_mask)
    CORR = masked_corr_coefficient(o, truth, test_mask)

    if not record_efficiency:
        return MAE, RMSE, MAPE, MSE, CORR, MRE, R2

    def _profile_two_stage_window():
        batch = first_batch
        T_inputs_p = batch["T_inputs"]
        local_node_p = T_inputs_p[:, :, batch["khop_mask"]]
        x0_mean_p = _encode_stage1_test(
            stage1, T_inputs_p, local_node_p, batch["A_q2"], batch["A_h2"], A_s,
            batch["khop_index"], unknow_set, bcc_ctx, cond_ctx=cond_ctx,
        )
        cond_embed_p = None
        if _stage2_mm_cond_enabled(cond_ctx):
            cond_embed_p = cond_ctx["node_embed_full"].unsqueeze(0).repeat(T_inputs_p.size(0), 1, 1)
        if uncertainty_head is not None:
            _, refined_mask_p = uncertainty_head(T_inputs_p, x0_mean_p, batch["A_q2"], batch["A_h2"])
        else:
            refined_mask_p = torch.ones_like(x0_mean_p)
        if use_ddim:
            diffusion.set_sample_strategy("ddim_multi" if sample_num > 1 else "ddim_one")
            diffusion.set_ddim_eta(ddim_eta)
        else:
            diffusion.set_sample_strategy("ddpm")
        diffusion.set_ddim_sample_steps(args.sample_steps)
        x_masked_p = T_inputs_p.permute(0, 2, 1).unsqueeze(1)
        obs_mask_p = np.expand_dims((batch["missing_inputs"] * batch["test_omask_slice"]).astype("float32"), axis=0)
        obs_mask_p = torch.from_numpy(obs_mask_p).to(device)
        obs_mask_p = obs_mask_p.permute(0, 2, 1).unsqueeze(1)
        x_anchor_p = x_masked_p + (1.0 - obs_mask_p) * x0_mean_p.permute(0, 2, 1).unsqueeze(1)
        state_anchor_p = torch.zeros_like(x_masked_p)
        if args.diffusion_target == "target" and hasattr(diffusion, "residual_std"):
            state_anchor_p = x_masked_p / diffusion.residual_scale.clamp(min=1e-6)
            state_anchor_p = (state_anchor_p - diffusion.residual_mean) / diffusion.residual_std.clamp(min=1e-6)
        refine_mask_p = refined_mask_p.permute(0, 2, 1).unsqueeze(1)
        samples_p = diffusion.evaluate(
            (x_anchor_p, obs_mask_p, state_anchor_p, None, None, supports_full, cond_embed_p),
            n_samples=sample_num,
            refine_mask=refine_mask_p,
        )
        samples_p = samples_p[:, :, 0].permute(0, 1, 3, 2)
        if hasattr(diffusion, "residual_std"):
            std_p = diffusion.residual_std.to(samples_p.device)
            mean_p = diffusion.residual_mean.to(samples_p.device)
            scale_p = diffusion.residual_scale.to(samples_p.device)
            samples_p = samples_p * std_p + mean_p
            samples_p = samples_p * scale_p
        if args.diffusion_target == "target":
            pred_stack_p = samples_p
        else:
            pred_stack_p = x0_mean_p.unsqueeze(1).repeat(1, samples_p.size(1), 1, 1) + samples_p
        if sample_agg == "median":
            return pred_stack_p.median(dim=1).values
        return pred_stack_p.mean(dim=1)

    efficiency = {
        "parameters": count_named_models({
            "stage1": stage1,
            "stage2": diffusion,
            "uncertainty_head": uncertainty_head,
        }),
        "timing": tracker.summary(),
        "flops": profile_callable_flops(_profile_two_stage_window, device),
        "config": {
            "sample_num": int(sample_num),
            "sample_agg": sample_agg,
            "use_ddim": bool(use_ddim),
            "ddim_eta": float(ddim_eta),
            "sample_steps": int(args.sample_steps),
        },
    }
    return MAE, RMSE, MAPE, MSE, CORR, MRE, R2, efficiency


def test_stage1(stage1, unknow_set, test_set, A_s, Missing0, device, scaler_test, dataset,
                bcc_ctx=None, cond_ctx=None,
                record_efficiency=False):
    test_data = test_set
    unknow_set = set(unknow_set)
    time_dim = stage1.time_window
    test_omask = np.ones(test_data.shape)

    if Missing0:
        test_omask[test_data == 0] = 0

    test_inputs = (test_data * test_omask).astype('float32')
    test_inputs_s = test_inputs

    missing_index = np.ones(np.shape(test_data))
    missing_index[:, list(unknow_set)] = 0
    missing_index_s = missing_index

    o = np.zeros([test_data.shape[0] // time_dim * time_dim, test_inputs_s.shape[1]])

    num_windows = test_data.shape[0] // time_dim
    tracker = InferenceTracker(device, warmup_steps=1 if record_efficiency and num_windows > 1 else 0) if record_efficiency else None
    if tracker is not None:
        tracker.reset_memory()
    first_batch = None

    for i in range(0, test_data.shape[0] // time_dim * time_dim, time_dim):
        inputs = test_inputs_s[i:i + time_dim, :]
        missing_inputs = missing_index_s[i:i + time_dim, :]
        T_inputs = inputs * missing_inputs

        T_inputs = np.expand_dims(T_inputs, axis=0)
        T_inputs = torch.from_numpy(T_inputs.astype('float32')).to(device)

        A_q2 = torch.from_numpy((calculate_random_walk_matrix(A_s).T).astype('float32')).to(device)
        A_h2 = torch.from_numpy((calculate_random_walk_matrix(A_s.T).T).astype('float32')).to(device)

        khop_list = [0 for _ in range(0, A_s.shape[0])]
        khop = get_missing_node_one_HOP(khop_list, A_s, unknow_set, dataset)
        khop_index = khop
        khop = khop.bool()

        local_node = torch.tensor(T_inputs).to(device)
        local_node = local_node[:, :, khop]
        local_node = local_node.to(device)

        if first_batch is None and record_efficiency:
            first_batch = {
                "T_inputs": T_inputs.detach().clone(),
                "A_q2": A_q2.detach().clone(),
                "A_h2": A_h2.detach().clone(),
                "khop_mask": khop.detach().clone(),
                "khop_index": list(khop_index),
            }

        if tracker is not None:
            tracker.start()
        with torch.no_grad():
            x0_mean = _encode_stage1_test(
                stage1, T_inputs, local_node, A_q2, A_h2, A_s, khop_index, unknow_set, bcc_ctx,
                cond_ctx=cond_ctx,
            )
        if tracker is not None:
            tracker.stop()

        imputation = x0_mean.detach().cpu().numpy()
        o[i:i + time_dim, :] = imputation[0, :, :]

    truth = test_inputs_s[0:test_set.shape[0] // time_dim * time_dim]
    o[missing_index_s[0:test_set.shape[0] // time_dim * time_dim] == 1] = \
        truth[missing_index_s[0:test_set.shape[0] // time_dim * time_dim] == 1]

    truth = scaler_test.inverse_transform(truth)
    o = scaler_test.inverse_transform(o)

    test_mask = 1 - missing_index_s[0:test_set.shape[0] // time_dim * time_dim]

    if Missing0:
        test_mask[truth == 0] = 0
        o[truth == 0] = 0

    MAE = masked_mae(o, truth, test_mask)
    RMSE = masked_rmse(o, truth, test_mask)
    MAPE = masked_mape(o, truth, test_mask)
    MSE = masked_mse(o, truth, test_mask)
    R2 = masked_r2(o, truth, test_mask)
    MRE = masked_mre(o, truth, test_mask)
    CORR = masked_corr_coefficient(o, truth, test_mask)

    if not record_efficiency:
        return MAE, RMSE, MAPE, MSE, CORR, MRE, R2

    def _profile_stage1_window():
        batch = first_batch
        local_node_p = batch["T_inputs"][:, :, batch["khop_mask"]]
        return _encode_stage1_test(
            stage1, batch["T_inputs"], local_node_p, batch["A_q2"], batch["A_h2"], A_s,
            batch["khop_index"], unknow_set, bcc_ctx, cond_ctx=cond_ctx,
        )

    efficiency = {
        "parameters": count_named_models({"stage1": stage1}),
        "timing": tracker.summary(),
        "flops": profile_callable_flops(_profile_stage1_window, device),
    }
    return MAE, RMSE, MAPE, MSE, CORR, MRE, R2, efficiency


def load_data(dataset, edge_threshold, need_bcc=False):
    temp_file = None
    if dataset == 'TZ-JUNCTION':
        from preprocessing.process_tz_junction import load_tz_junction_data
        A, X = load_tz_junction_data()
        X = X[:, :, 0]
        X = X.transpose()
        temp_file = "TZ_JUNCTION"
    elif dataset == "TERRA":
        from preprocessing.process_terra import load_terra_uk_10x10_data
        A, X = load_terra_uk_10x10_data()
        temp_file = "TERRA"
    elif dataset == "TERRA-CH":
        from preprocessing.process_terra_china_random import load_terra_china_random_data
        A, X = load_terra_china_random_data()
        temp_file = "TERRA-CH"
    elif dataset == "NYC":
        from preprocessing.process_nyc import load_nyc_bike_data
        A, X = load_nyc_bike_data(
            flow_path=args.nyc_data_path,
            min_area_mean=args.nyc_min_mean,
        )
        temp_file = "NYC"
    else:
        raise FileExistsError("Dataset does not exist")

    train_ratio, val_ratio, test_ratio = partition.split("/")

    train_len = int(X.shape[1] * 0.1 * int(train_ratio))
    val_len = int(X.shape[1] * 0.1 * int(val_ratio))
    test_len = X.shape[1] - train_len - val_len

    training_set = X[:, :train_len].transpose()
    val_set = X[:, train_len: train_len + val_len].transpose()
    test_set = X[:, -test_len:].transpose()

    num_sample = int(X.shape[0] * missing_rate)
    unknow_set = rand.choice(list(range(0, X.shape[0])), num_sample, replace=False)
    unknow_set = set(unknow_set)

    full_set = set(range(0, X.shape[0]))
    know_set = full_set - unknow_set
    training_set_s = training_set[:, list(know_set)]
    val_set_s = val_set[:, list(know_set)]

    A_s = A[:, list(know_set)][list(know_set), :]

    train_min_global = np.min(training_set_s)
    train_max_global = np.max(training_set_s)
    train_mean = np.mean(training_set_s)
    train_std = np.std(training_set_s)

    if  dataset == "TZ-JUNCTION" or dataset == "TERRA" or dataset == "TERRA-CH" or dataset == "NYC":
        scaler = StandardScaler(mean=train_mean, std=train_std)
    else:
        scaler = MinMaxScaler(min_val=train_min_global, max_val=train_max_global)

    training_set_s = scaler.transform(training_set_s)
    val_set_s = scaler.transform(val_set_s)
    test_set = scaler.transform(test_set)

    scaler_observed_nodes = scaler
    scaler_test = scaler

    print("**" * 15)
    print("Test Adj mat info:")
    avg_degree_full, max_degree_full, min_degree_full, degree_variance_full, degree_std_full, sp_degree_full = calculate_degree_statistics(A)
    print(f"    * avg_degree: {avg_degree_full:.2f}")
    print(f"    * max_degree: {max_degree_full}")
    print(f"    * min_degree: {min_degree_full}")
    print(f"    * degree_variance: {degree_variance_full:.2f}")
    print(f"    * degree_std: {degree_std_full:.2f}")
    print(f"    * sp_degree: {sp_degree_full:.2f}")
    print("**" * 15)
    print("**" * 15)
    print("Train Adj mat info:")
    avg_degree, max_degree, min_degree, degree_variance, degree_std, sp_degree = calculate_degree_statistics(A_s)
    print(f"    * avg_degree: {avg_degree:.2f}")
    print(f"    * max_degree: {max_degree}")
    print(f"    * min_degree: {min_degree}")
    print(f"    * degree_variance: {degree_variance:.2f}")
    print(f"    * degree_std: {degree_std:.2f}")
    print(f"    * sp_degree: {sp_degree:.2f}")
    print("**" * 15)

    bcc_ctx = None
    if need_bcc:
        BBC_full, notMap_full, positive_select_full, negative_select_full, negative_art_full = get_BBC(A, dataset, edge_threshold)
        BBC_sub, notMap_sub, positive_select_sub, negative_select_sub, negative_art_sub = get_BBC(A_s, dataset, edge_threshold)
        bcc_ctx = {
            "BBC_full": BBC_full,
            "notMap_full": notMap_full,
            "positive_select_full": positive_select_full,
            "negative_select_full": negative_select_full,
            "negative_art_full": negative_art_full,
            "BBC_sub": BBC_sub,
            "notMap_sub": notMap_sub,
            "positive_select_sub": positive_select_sub,
            "negative_select_sub": negative_select_sub,
            "negative_art_sub": negative_art_sub,
        }

    return A, X, training_set, val_set, test_set, unknow_set, full_set, know_set, training_set_s, val_set_s, A_s, \
        scaler_observed_nodes, scaler_test, sp_degree, sp_degree_full, temp_file, bcc_ctx


def load_llava_embeddings(img_path, txt_path, device):
    if not os.path.exists(img_path):
        raise FileNotFoundError(f"LLaVA image embedding not found: {img_path}")
    if not os.path.exists(txt_path):
        raise FileNotFoundError(f"LLaVA text embedding not found: {txt_path}")
    img = np.load(img_path)
    txt = np.load(txt_path)
    if img.ndim != 2 or txt.ndim != 2:
        raise ValueError(f"Expected 2D embedding arrays, got img {img.shape}, txt {txt.shape}")
    if img.shape[0] != txt.shape[0]:
        raise ValueError(f"Image/text embeddings have different node counts: {img.shape[0]} vs {txt.shape[0]}")
    img_t = torch.from_numpy(img.astype("float32")).to(device)
    txt_t = torch.from_numpy(txt.astype("float32")).to(device)
    return img_t, txt_t


def _align_nyc_embeddings_to_current_graph(*embeddings):
    from preprocessing.process_nyc import _load_nyc_area_ids

    current_area_ids = _load_nyc_area_ids(
        area_ids_path="datasets/nyc/bike_flow_area_sum.csv",
        flow_path=args.nyc_data_path,
        min_area_mean=args.nyc_min_mean,
    )
    full_area_ids = _load_nyc_area_ids(
        area_ids_path="datasets/nyc/bike_flow_area_sum.csv",
        flow_path=args.nyc_data_path,
        min_area_mean=None,
    )
    index_by_area = {aid: idx for idx, aid in enumerate(full_area_ids)}
    keep_idx = [index_by_area[aid] for aid in current_area_ids]

    aligned = []
    for emb in embeddings:
        if emb is None:
            aligned.append(None)
            continue
        if emb.size(0) == len(current_area_ids):
            aligned.append(emb)
            continue
        if emb.size(0) != len(full_area_ids):
            raise ValueError(
                f"NYC embedding node count {emb.size(0)} does not match filtered graph "
                f"{len(current_area_ids)} or full graph {len(full_area_ids)}."
            )
        index = torch.tensor(keep_idx, device=emb.device, dtype=torch.long)
        aligned.append(emb.index_select(dim=0, index=index))
    return aligned if len(aligned) > 1 else aligned[0]


def _resolve_llava_paths(dataset_name, img_path, txt_path):
    if img_path != "auto" and txt_path != "auto":
        return img_path, txt_path
    base = {
        "TERRA": "datasets/terra/embeddings",
        "TERRA-CH": "datasets/terra/embeddings_china_random_100",
        "TZ-JUNCTION": "datasets/tz-junction/embeddings",
        "NYC": "datasets/nyc/embeddings",
    }.get(dataset_name, None)
    if base is None:
        return img_path, txt_path
    img_resolved = img_path if img_path != "auto" else f"{base}/llava_img.npy"
    txt_resolved = txt_path if txt_path != "auto" else f"{base}/llava_txt.npy"
    return img_resolved, txt_resolved


def _build_cond_ctx(dataset_name, know_set):
    if not args.use_llava_cond:
        return None
    if dataset_name not in {"TERRA", "TERRA-CH", "TZ-JUNCTION", "NYC"}:
        print(f"[warn] --use_llava_cond ignored for dataset {dataset_name} (no multimodal data).")
        return None

    llava_img_path, llava_txt_path = _resolve_llava_paths(
        dataset_name, args.llava_img_embed_path, args.llava_txt_embed_path
    )
    observed_nodes = sorted(list(know_set))
    if dataset_name == "TZ-JUNCTION":
        node_txt = np.load(llava_txt_path).astype("float32")
        node_txt = torch.from_numpy(node_txt).to(device)
        return {
            "node_txt_full": node_txt,
            "node_txt_obs": node_txt[observed_nodes],
            "node_embed_full": node_txt,
            "node_embed_obs": node_txt[observed_nodes],
            "txt_dim": node_txt.size(1),
            "embed_dim": node_txt.size(1),
        }

    node_img, node_txt = load_llava_embeddings(llava_img_path, llava_txt_path, device)
    if dataset_name == "NYC":
        node_img, node_txt = _align_nyc_embeddings_to_current_graph(node_img, node_txt)
    node_embed_full = torch.cat([node_img, node_txt], dim=1)
    return {
        "node_img_full": node_img,
        "node_txt_full": node_txt,
        "node_img_obs": node_img[observed_nodes],
        "node_txt_obs": node_txt[observed_nodes],
        "node_embed_full": node_embed_full,
        "node_embed_obs": node_embed_full[observed_nodes],
        "img_dim": node_img.size(1),
        "txt_dim": node_txt.size(1),
        "embed_dim": node_embed_full.size(1),
    }


def _build_stage1_model(sp_degree, cond_ctx, testing):
    return DeMISTWithCond(
        sp_degree, args.time_window, args.hidden_size, args.beta, testing=testing,
        tcn_dropout=getattr(args, "tcn_dropout", 0.0),
        use_mm_qformer_sdgs=getattr(args, "use_mm_qformer_sdgs", False),
        semantic_embed_dim=(cond_ctx["embed_dim"] if (cond_ctx is not None and getattr(args, "use_mm_qformer_sdgs", False)) else None),
        mm_qformer_heads=getattr(args, "mm_qformer_heads", 4),
        mm_qformer_lambda=getattr(args, "mm_qformer_sdgs_lambda", 0.25),
    )


def _load_stage1_model(stage1_ckpt_path, sp_degree, cond_ctx):
    stage1 = _build_stage1_model(sp_degree, cond_ctx, testing=True)
    stage1.load_state_dict(torch.load(stage1_ckpt_path))
    stage1 = stage1.to(device)
    stage1.eval()
    return stage1


def _load_diffusion_stage2_model(stage2_ckpt_path, n_o_n_m, cond_ctx):
    ckpt = torch.load(stage2_ckpt_path)
    cond_dim = cond_ctx["embed_dim"] if _stage2_mm_cond_enabled(cond_ctx) else None
    diff_config = easydict.EasyDict({
        "N": args.diffusion_steps,
        "sample_steps": args.sample_steps,
        "sample_strategy": "ddim_one" if args.use_ddim else "ddpm",
        "device": device,
        "beta_start": args.beta_start,
        "beta_end": args.beta_end,
        "beta_schedule": "uniform",
        "epsilon_theta": "UGnet",
        "d_h": args.hidden_size,
        "T_h": args.time_window,
        "T_p": 0,
        "F": 1,
        "V": n_o_n_m,
        "cond_dim": cond_dim,
        "use_anchor_mask_cond": True,
        "supports_len": 2,
        "channel_multipliers": [1, 2, 2],
    })
    stage2_model = DiffSTG(diff_config).to(device)
    stage2_model.load_state_dict(ckpt["diffusion"] if isinstance(ckpt, dict) and "diffusion" in ckpt else ckpt)
    if isinstance(ckpt, dict) and "diffusion_stats" in ckpt:
        stats = ckpt["diffusion_stats"]
        stage2_model.residual_mean = torch.tensor(stats.get("mean", 0.0), device=device)
        stage2_model.residual_std = torch.tensor(stats.get("std", 1.0), device=device)
        stage2_model.residual_scale = torch.tensor(stats.get("scale", args.residual_scale), device=device)
    else:
        stage2_model.residual_mean = torch.tensor(0.0, device=device)
        stage2_model.residual_std = torch.tensor(1.0, device=device)
        stage2_model.residual_scale = torch.tensor(args.residual_scale, device=device)
    stage2_model.eval()

    uncertainty_head = None
    if (not args.no_uncertainty) and isinstance(ckpt, dict) and "uncertainty" in ckpt:
        uncertainty_head = UncertaintyHead(args.time_window, args.time_window, args.hidden_size, refine_tau=args.refine_tau).to(device)
        uncertainty_head.load_state_dict(ckpt["uncertainty"])
        uncertainty_head.eval()
    return stage2_model, uncertainty_head


def _build_batch(data_s, A_s, n_o_n_m, n_m, h):
    t_random = np.random.randint(0, high=(data_s.shape[0] - h), size=batch_size, dtype='l')
    know_mask = set(random.sample(range(0, data_s.shape[1]), n_o_n_m))
    feed_batch = []
    for j in range(batch_size):
        feed_batch.append(data_s[t_random[j]: t_random[j] + h, :][:, list(know_mask)])

    inputs = np.array(feed_batch)
    inputs_omask = np.ones(np.shape(inputs))
    if dataset not in {'NREL-PA', 'NYC'}:
        inputs_omask[inputs == 0] = 0

    missing_index = np.ones((inputs.shape))
    missing_mask = random.sample(range(0, n_o_n_m), n_m)
    missing_index[:, :, missing_mask] = 0

    mask_predict = np.zeros((inputs.shape))
    mask_predict[:, :, missing_mask] = 1
    mask_predict = torch.from_numpy(mask_predict).to(device)

    Mf_inputs = inputs * inputs_omask * missing_index
    Mf_inputs = torch.from_numpy(Mf_inputs.astype('float32')).to(device)

    A_dynamic = A_s[list(know_mask), :][:, list(know_mask)]
    A_q = torch.from_numpy((calculate_random_walk_matrix(A_dynamic).T).astype('float32')).to(device)
    A_h = torch.from_numpy((calculate_random_walk_matrix(A_dynamic.T).T).astype('float32')).to(device)

    khop_list = [0 for _ in range(0, n_o_n_m)]
    khop = get_missing_node_one_HOP(khop_list, A_dynamic, missing_mask, dataset)
    khop_index = khop.detach()
    khop = khop.bool()

    Mf_inputs_local_node = torch.tensor(inputs.astype('float32') * inputs_omask.astype('float32'))
    Mf_inputs_local_node = Mf_inputs_local_node[:, :, khop]
    Mf_inputs_local_node = Mf_inputs_local_node.to(device)

    outputs_raw = torch.from_numpy(inputs).to(device)
    outputs_f32 = torch.from_numpy(inputs.astype('float32')).to(device)

    return {
        "inputs": inputs,
        "inputs_omask": inputs_omask,
        "missing_mask": missing_mask,
        "mask_predict": mask_predict,
        "know_mask_list": list(know_mask),
        "Mf_inputs": Mf_inputs,
        "A_dynamic": A_dynamic,
        "A_q": A_q,
        "A_h": A_h,
        "khop_index": khop_index,
        "khop": khop,
        "Mf_inputs_local_node": Mf_inputs_local_node,
        "outputs_raw": outputs_raw,
        "outputs_f32": outputs_f32,
    }


def _train_stage1_common(A_s, training_set_s, val_set_s, n_o_n_m, n_m, h, build_model,
                         forward_fn, loss_fn, steps_per_epoch=None):
    KrigModel = build_model()

    def init_weights(m):
        if hasattr(m, 'weight') and hasattr(m.weight, 'data'):
            if m.weight.data.dim() >= 2:
                nn.init.xavier_uniform_(m.weight.data)
            else:
                nn.init.ones_(m.weight.data)
        if hasattr(m, 'bias') and hasattr(m.bias, 'data') and m.bias.data is not None:
            nn.init.zeros_(m.bias.data)

    KrigModel.apply(init_weights)
    KrigModel.to(device)
    criterion = nn.MSELoss(reduction='mean')
    optimizer = torch.optim.Adam(KrigModel.parameters(), lr=learning_rate)

    min_val_score = 1e6
    best_epoch = None
    stop_epoch = 0
    best_model = None
    train_loss_hist = []
    val_loss_hist = []
    train_diff_loss_hist = []
    val_diff_loss_hist = []
    train_total_loss_hist = []
    val_total_loss_hist = []

    for epoch in tqdm(range(stage1_epochs)):
        KrigModel.train()
        epoch_train_losses = []
        train_steps = steps_per_epoch or (training_set_s.shape[0] // (h * batch_size))
        for _ in range(train_steps):
            batch = _build_batch(training_set_s, A_s, n_o_n_m, n_m, h)
            optimizer.zero_grad()
            X_res, spatial_loss = forward_fn(KrigModel, batch)
            loss = loss_fn(criterion, batch, X_res, spatial_loss, is_train=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(KrigModel.parameters(), max_norm=clip)
            optimizer.step()
            epoch_train_losses.append(loss.detach().cpu())

        KrigModel.eval()
        val_loss = []
        val_steps = steps_per_epoch or (val_set_s.shape[0] // (h * batch_size))
        for _ in range(val_steps):
            batch = _build_batch(val_set_s, A_s, n_o_n_m, n_m, h)
            X_res, spatial_loss = forward_fn(KrigModel, batch)
            val_mse = loss_fn(criterion, batch, X_res, spatial_loss, is_train=False)
            val_loss.append(val_mse.detach().cpu())

        mean_val = np.mean(val_loss)
        mean_train = np.mean(epoch_train_losses) if len(epoch_train_losses) > 0 else mean_val
        train_loss_hist.append(mean_train)
        val_loss_hist.append(mean_val)
        print("stage1 epoch: ", epoch, "val_MSE: ", mean_val)
        if mean_val < min_val_score:
            min_val_score = mean_val
            stop_epoch = 0
            best_model = copy.deepcopy(KrigModel.state_dict())
            best_epoch = epoch
        else:
            stop_epoch += 1
            if stop_epoch > early_stop:
                break

    return best_model, best_epoch, train_loss_hist, val_loss_hist


def _train_stage2_common(stage1_model, A_s, training_set_s, val_set_s, n_o_n_m, n_m, h,
                         stats_fn, residual_prep_fn, cond_ctx=None, steps_per_epoch=None,
                         uncertainty_steps_per_epoch=None,
                         use_uncertainty=True, use_anchor_mask_cond=False):
    cond_dim = cond_ctx["embed_dim"] if _stage2_mm_cond_enabled(cond_ctx) else None
    config = easydict.EasyDict({
        "N": args.diffusion_steps,
        "sample_steps": args.sample_steps,
        "sample_strategy": "ddim_one" if args.use_ddim else "ddpm",
        "device": device,
        "beta_start": args.beta_start,
        "beta_end": args.beta_end,
        "beta_schedule": "uniform",
        "epsilon_theta": "UGnet",
        "d_h": args.hidden_size,
        "T_h": h,
        "T_p": 0,
        "F": 1,
        "V": n_o_n_m,
        "cond_dim": cond_dim,
        "use_anchor_mask_cond": use_anchor_mask_cond,
        "supports_len": 2,
        "channel_multipliers": [1, 2, 2],
    })
    diffusion = DiffSTG(config).to(device)
    uncertainty_head = UncertaintyHead(h, h, args.hidden_size, refine_tau=args.refine_tau).to(device) if use_uncertainty else None
    optimizer = torch.optim.Adam(diffusion.parameters(), lr=args.stage2_learning_rate)
    u_optimizer = torch.optim.Adam(uncertainty_head.parameters(), lr=args.stage2_learning_rate) if uncertainty_head is not None else None

    min_val_score = 1e6
    best_epoch = None
    stop_epoch = 0
    best_model = None
    train_loss_hist = []
    val_loss_hist = []
    train_diff_loss_hist = []
    val_diff_loss_hist = []
    train_total_loss_hist = []
    val_total_loss_hist = []

    stage1_model.eval()
    for param in stage1_model.parameters():
        param.requires_grad = False

    stat_batches = max(1, min(100, training_set_s.shape[0] // (h * batch_size)))
    total_count = 0
    sum_res = 0.0
    sum_res2 = 0.0
    for _ in range(stat_batches):
        batch = _build_batch(training_set_s, A_s, n_o_n_m, n_m, h)
        with torch.no_grad():
            res_flat = stats_fn(stage1_model, batch, cond_ctx)
        sum_res += res_flat.sum().item()
        sum_res2 += (res_flat ** 2).sum().item()
        total_count += res_flat.numel()

    if total_count > 0:
        mean_res = sum_res / total_count
        var_res = max(0.0, sum_res2 / total_count - mean_res ** 2)
        std_res = float(np.sqrt(var_res)) if var_res > 1e-12 else 1.0
    else:
        mean_res = 0.0
        std_res = 1.0
    diffusion.residual_mean = torch.tensor(mean_res, device=device)
    diffusion.residual_std = torch.tensor(std_res, device=device)
    diffusion.residual_scale = torch.tensor(args.residual_scale, device=device)

    def _build_supports(a_dynamic_np):
        a1 = asym_adj(a_dynamic_np)
        a2 = asym_adj(a_dynamic_np.T)
        a1_t = torch.from_numpy(np.asarray(a1)).to(device)
        a2_t = torch.from_numpy(np.asarray(a2)).to(device)
        return torch.stack([a1_t, a2_t], dim=0)

    def _normalize_residual(x):
        x = x / diffusion.residual_scale.clamp(min=1e-6)
        x = (x - diffusion.residual_mean) / diffusion.residual_std.clamp(min=1e-6)
        return x

    def _build_diffusion_condition(x_masked, supports, cond_embed=None, obs_mask=None, x0_mean=None):
        if use_anchor_mask_cond:
            if obs_mask is None:
                raise ValueError("obs_mask is required when use_anchor_mask_cond=True")
            if x0_mean is None:
                raise ValueError("x0_mean is required when use_anchor_mask_cond=True")
            x0_cond = x0_mean.permute(0, 2, 1).unsqueeze(1)
            x_anchor = x_masked + (1.0 - obs_mask) * x0_cond
            state_anchor = torch.zeros_like(x_masked)
            if args.diffusion_target == "target":
                state_anchor = _normalize_residual(x_masked)
            return (x_anchor, obs_mask, state_anchor, None, None, supports, cond_embed)
        return (x_masked, None, None, supports, cond_embed)

    def _diffstg_loss(x0, x_masked, supports, cond_embed=None, obs_mask=None, x0_mean=None,
                      refine_mask=None, weight_mask=None):
        # x0/x_masked: (B, F, V, T)
        t = torch.randint(0, diffusion.N, (x0.shape[0],), device=x0.device, dtype=torch.long)
        eps = torch.randn_like(x0)
        c = _build_diffusion_condition(
            x_masked, supports, cond_embed=cond_embed, obs_mask=obs_mask, x0_mean=x0_mean
        )
        xt = diffusion.q_xt_x0(x0, t, eps, refine_mask=refine_mask, c=c)
        eps_theta = diffusion.eps_model(xt, t, diffusion._eps_condition(c))
        if weight_mask is not None:
            w = weight_mask if weight_mask.dim() == 4 else weight_mask.unsqueeze(1)
            loss = torch.sum(((eps - eps_theta) ** 2) * w) / w.sum().clamp(min=1.0)
            return loss
        return F.mse_loss(eps, eps_theta)

    pretrain_u_epochs = args.uncertainty_epochs
    if uncertainty_head is not None and pretrain_u_epochs > 0:
        best_u_state = None
        best_u_val = float("inf")
        for epoch in tqdm(range(pretrain_u_epochs)):
            uncertainty_head.train()
            epoch_u_losses = []
            train_steps = uncertainty_steps_per_epoch or (training_set_s.shape[0] // (h * batch_size))
            for _ in range(train_steps):
                batch = _build_batch(training_set_s, A_s, n_o_n_m, n_m, h)
                with torch.no_grad():
                    _, x0_mean, _, _ = residual_prep_fn(stage1_model, batch, cond_ctx)
                pred_err, refined_mask = uncertainty_head(batch["Mf_inputs"], x0_mean, batch["A_q"], batch["A_h"])
                if x0_mean.size(2) != batch["outputs_f32"].size(2):
                    missing_idx = torch.tensor(batch["missing_mask"], device=device, dtype=torch.long)
                    err_target = torch.abs(batch["outputs_f32"].index_select(dim=2, index=missing_idx) - x0_mean)
                    mask_u = torch.ones_like(pred_err)
                else:
                    err_target = torch.abs(batch["outputs_f32"] - x0_mean)
                    mask_u = batch["mask_predict"].float()
                u_denom = mask_u.sum().clamp(min=1.0)
                huber = F.smooth_l1_loss(pred_err, err_target, reduction="none", beta=args.u_huber_delta)
                huber = torch.sum(huber * mask_u) / u_denom
                pred_mean = torch.sum(pred_err * mask_u) / u_denom
                pred_var = torch.sum(((pred_err - pred_mean) ** 2) * mask_u) / u_denom
                var_penalty = F.relu(args.u_var_floor - pred_var)
                u_loss = huber + args.u_var_lambda * var_penalty
                if u_optimizer is not None:
                    u_optimizer.zero_grad()
                u_loss.backward()
                torch.nn.utils.clip_grad_norm_(uncertainty_head.parameters(), max_norm=clip)
                if u_optimizer is not None:
                    u_optimizer.step()
                epoch_u_losses.append(u_loss.detach().cpu())

            uncertainty_head.eval()
            val_steps = uncertainty_steps_per_epoch or (val_set_s.shape[0] // (h * batch_size))
            val_u_losses = []
            for _ in range(val_steps):
                batch = _build_batch(val_set_s, A_s, n_o_n_m, n_m, h)
                with torch.no_grad():
                    _, x0_mean, _, _ = residual_prep_fn(stage1_model, batch, cond_ctx)
                    pred_err, refined_mask = uncertainty_head(batch["Mf_inputs"], x0_mean, batch["A_q"], batch["A_h"])
                    if x0_mean.size(2) != batch["outputs_f32"].size(2):
                        missing_idx = torch.tensor(batch["missing_mask"], device=device, dtype=torch.long)
                        err_target = torch.abs(batch["outputs_f32"].index_select(dim=2, index=missing_idx) - x0_mean)
                        mask_u = torch.ones_like(pred_err)
                    else:
                        err_target = torch.abs(batch["outputs_f32"] - x0_mean)
                        mask_u = batch["mask_predict"].float()
                    u_denom = mask_u.sum().clamp(min=1.0)
                    huber = F.smooth_l1_loss(pred_err, err_target, reduction="none", beta=args.u_huber_delta)
                    huber = torch.sum(huber * mask_u) / u_denom
                    pred_mean = torch.sum(pred_err * mask_u) / u_denom
                    pred_var = torch.sum(((pred_err - pred_mean) ** 2) * mask_u) / u_denom
                    var_penalty = F.relu(args.u_var_floor - pred_var)
                    u_loss = huber + args.u_var_lambda * var_penalty
                val_u_losses.append(u_loss.detach().cpu())

            mean_u_train = np.mean(epoch_u_losses) if len(epoch_u_losses) > 0 else 0.0
            mean_u_val = np.mean(val_u_losses) if len(val_u_losses) > 0 else 0.0
            print("stage2 pretrain u epoch: ", epoch, "u_loss (train/val): ", float(mean_u_train), "/", float(mean_u_val))
            if mean_u_val < best_u_val:
                best_u_val = mean_u_val
                best_u_state = copy.deepcopy(uncertainty_head.state_dict())

        if best_u_state is not None:
            uncertainty_head.load_state_dict(best_u_state)
        uncertainty_head.eval()
        for param in uncertainty_head.parameters():
            param.requires_grad = False
        u_optimizer = None

    for epoch in tqdm(range(stage2_epochs)):
        diffusion.train()
        epoch_train_losses = []
        epoch_train_total_losses = []
        epoch_u_losses = []
        train_steps = steps_per_epoch or (training_set_s.shape[0] // (h * batch_size))
        train_refine_stats = None
        train_pred_stats = None
        train_err_stats = None
        for step_idx in range(train_steps):
            batch = _build_batch(training_set_s, A_s, n_o_n_m, n_m, h)
            with torch.no_grad():
                target, x0_mean, mask, cond_embed = residual_prep_fn(stage1_model, batch, cond_ctx)
            # Uncertainty prediction (missing nodes supervised)
            if uncertainty_head is not None:
                update_uncertainty = False
                with torch.no_grad():
                    pred_err, refined_mask = uncertainty_head(batch["Mf_inputs"], x0_mean, batch["A_q"], batch["A_h"])
                pred_err = pred_err.detach()
                refined_mask = refined_mask.detach()
                if x0_mean.size(2) != batch["outputs_f32"].size(2):
                    missing_idx = torch.tensor(batch["missing_mask"], device=device, dtype=torch.long)
                    err_target = torch.abs(batch["outputs_f32"].index_select(dim=2, index=missing_idx) - x0_mean)
                    mask_u = torch.ones_like(pred_err)
                else:
                    err_target = torch.abs(batch["outputs_f32"] - x0_mean)
                    mask_u = batch["mask_predict"].float()
                u_loss = torch.tensor(0.0, device=device)
                refined_weight = mask_u * refined_mask
                err_np = err_target.detach().cpu().numpy()
                ref_np = refined_mask.detach().cpu().numpy()
                pred_np = pred_err.detach().cpu().numpy()
                if train_refine_stats is None:
                    train_refine_stats = (float(ref_np.min()), float(ref_np.mean()), float(ref_np.max()))
                    train_pred_stats = (float(pred_np.min()), float(pred_np.mean()), float(pred_np.max()))
                    train_err_stats = (float(err_np.min()), float(err_np.mean()), float(err_np.max()))
            else:
                u_loss = torch.tensor(0.0, device=device)
                refined_mask = torch.ones_like(target)
                refined_weight = mask if mask is not None else None
            optimizer.zero_grad()
            if u_optimizer is not None and update_uncertainty:
                u_optimizer.zero_grad()
            supports = _build_supports(batch["A_dynamic"])
            target_norm = _normalize_residual(target)
            x0 = target_norm.permute(0, 2, 1).unsqueeze(1)
            x_masked = batch["Mf_inputs"].permute(0, 2, 1).unsqueeze(1)
            obs_mask = torch.from_numpy(batch["inputs_omask"].astype('float32')).to(device)
            obs_mask = obs_mask * (1.0 - batch["mask_predict"].float())
            obs_mask = obs_mask.permute(0, 2, 1).unsqueeze(1)
            refine_mask_stg = refined_mask.permute(0, 2, 1).unsqueeze(1)
            weight_mask = None
            if refined_weight is not None:
                weight_mask = refined_weight.permute(0, 2, 1).unsqueeze(1)
            loss = _diffstg_loss(
                x0, x_masked, supports, cond_embed=cond_embed, obs_mask=obs_mask,
                x0_mean=x0_mean, refine_mask=refine_mask_stg, weight_mask=weight_mask
            )
            total_loss = loss + u_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(diffusion.parameters(), max_norm=clip)
            if uncertainty_head is not None and update_uncertainty:
                torch.nn.utils.clip_grad_norm_(uncertainty_head.parameters(), max_norm=clip)
            optimizer.step()
            if u_optimizer is not None and update_uncertainty:
                u_optimizer.step()
            epoch_train_losses.append(loss.detach().cpu())
            epoch_train_total_losses.append(total_loss.detach().cpu())
            epoch_u_losses.append(u_loss.detach().cpu())

        diffusion.eval()
        val_loss = []
        val_diff_loss = []
        val_u_loss = []
        val_steps = steps_per_epoch or (val_set_s.shape[0] // (h * batch_size))
        val_refine_stats = None
        val_pred_stats = None
        val_err_stats = None
        for _ in range(val_steps):
            batch = _build_batch(val_set_s, A_s, n_o_n_m, n_m, h)
            with torch.no_grad():
                target, x0_mean, mask, cond_embed = residual_prep_fn(stage1_model, batch, cond_ctx)
                if uncertainty_head is not None:
                    pred_err, refined_mask = uncertainty_head(batch["Mf_inputs"], x0_mean, batch["A_q"], batch["A_h"])
                    if x0_mean.size(2) != batch["outputs_f32"].size(2):
                        missing_idx = torch.tensor(batch["missing_mask"], device=device, dtype=torch.long)
                        err_target = torch.abs(batch["outputs_f32"].index_select(dim=2, index=missing_idx) - x0_mean)
                        mask_u = torch.ones_like(pred_err)
                    else:
                        err_target = torch.abs(batch["outputs_f32"] - x0_mean)
                        mask_u = batch["mask_predict"].float()
                    u_denom = mask_u.sum().clamp(min=1.0)
                    huber = F.smooth_l1_loss(pred_err, err_target, reduction="none", beta=args.u_huber_delta)
                    huber = torch.sum(huber * mask_u) / u_denom
                    pred_mean = torch.sum(pred_err * mask_u) / u_denom
                    pred_var = torch.sum(((pred_err - pred_mean) ** 2) * mask_u) / u_denom
                    var_penalty = F.relu(args.u_var_floor - pred_var)
                    u_loss = huber + args.u_var_lambda * var_penalty
                    refined_weight = mask_u * refined_mask
                    supports = _build_supports(batch["A_dynamic"])
                    target_norm = _normalize_residual(target)
                    x0 = target_norm.permute(0, 2, 1).unsqueeze(1)
                    x_masked = batch["Mf_inputs"].permute(0, 2, 1).unsqueeze(1)
                    obs_mask = torch.from_numpy(batch["inputs_omask"].astype('float32')).to(device)
                    obs_mask = obs_mask * (1.0 - batch["mask_predict"].float())
                    obs_mask = obs_mask.permute(0, 2, 1).unsqueeze(1)
                    weight_mask = refined_weight.permute(0, 2, 1).unsqueeze(1)
                    refine_mask_stg = refined_mask.permute(0, 2, 1).unsqueeze(1)
                    val_diff = _diffstg_loss(
                        x0, x_masked, supports, cond_embed=cond_embed, obs_mask=obs_mask,
                        x0_mean=x0_mean, refine_mask=refine_mask_stg, weight_mask=weight_mask
                    )
                    val_mse = val_diff + u_loss
                    err_np = err_target.detach().cpu().numpy()
                    ref_np = refined_mask.detach().cpu().numpy()
                    pred_np = pred_err.detach().cpu().numpy()
                    if val_refine_stats is None:
                        val_refine_stats = (float(ref_np.min()), float(ref_np.mean()), float(ref_np.max()))
                        val_pred_stats = (float(pred_np.min()), float(pred_np.mean()), float(pred_np.max()))
                        val_err_stats = (float(err_np.min()), float(err_np.mean()), float(err_np.max()))
                else:
                    refined_mask = torch.ones_like(target)
                    supports = _build_supports(batch["A_dynamic"])
                    target_norm = _normalize_residual(target)
                    x0 = target_norm.permute(0, 2, 1).unsqueeze(1)
                    x_masked = batch["Mf_inputs"].permute(0, 2, 1).unsqueeze(1)
                    obs_mask = torch.from_numpy(batch["inputs_omask"].astype('float32')).to(device)
                    obs_mask = obs_mask * (1.0 - batch["mask_predict"].float())
                    obs_mask = obs_mask.permute(0, 2, 1).unsqueeze(1)
                    refine_mask_stg = refined_mask.permute(0, 2, 1).unsqueeze(1)
                    val_diff = _diffstg_loss(
                        x0, x_masked, supports, cond_embed=cond_embed, obs_mask=obs_mask,
                        x0_mean=x0_mean, refine_mask=refine_mask_stg, weight_mask=None
                    )
                    val_mse = val_diff
                    u_loss = torch.tensor(0.0, device=device)
            val_loss.append(val_mse.detach().cpu())
            val_diff_loss.append(val_diff.detach().cpu())
            val_u_loss.append(u_loss.detach().cpu())

        mean_val = np.mean(val_loss)
        mean_train = np.mean(epoch_train_losses) if len(epoch_train_losses) > 0 else mean_val
        mean_train_total = np.mean(epoch_train_total_losses) if len(epoch_train_total_losses) > 0 else mean_val
        mean_val_diff = np.mean(val_diff_loss) if len(val_diff_loss) > 0 else mean_val
        mean_val_u = np.mean(val_u_loss) if len(val_u_loss) > 0 else 0.0
        mean_u = np.mean(epoch_u_losses) if len(epoch_u_losses) > 0 else 0.0
        train_loss_hist.append(mean_train)
        val_loss_hist.append(mean_val)
        train_diff_loss_hist.append(mean_train)
        val_diff_loss_hist.append(mean_val_diff)
        train_total_loss_hist.append(mean_train_total)
        val_total_loss_hist.append(mean_val)
        print("stage2 epoch: ", epoch)
        print("    diffusion loss (train/val): ", float(mean_train), "/", float(mean_val_diff))
        print("    total loss     (train/val): ", float(mean_train_total), "/", float(mean_val))
        if uncertainty_head is not None:
            print("    u_loss        (train/val): ", float(mean_u), "/", float(mean_val_u))
            if epoch % 5 == 0 and train_refine_stats is not None and train_pred_stats is not None:
                rmin, rmean, rmax = train_refine_stats
                pmin, pmean, pmax = train_pred_stats
                emin, emean, emax = train_err_stats if train_err_stats is not None else (0.0, 0.0, 0.0)
                print(f"    refine_mask (train) min/mean/max: {rmin:.4f}/{rmean:.4f}/{rmax:.4f}")
                print(f"    pred_err   (train) min/mean/max: {pmin:.4f}/{pmean:.4f}/{pmax:.4f}")
                print(f"    err_target (train) min/mean/max: {emin:.4f}/{emean:.4f}/{emax:.4f}")
            if epoch % 5 == 0 and val_refine_stats is not None and val_pred_stats is not None:
                rmin, rmean, rmax = val_refine_stats
                pmin, pmean, pmax = val_pred_stats
                emin, emean, emax = val_err_stats if val_err_stats is not None else (0.0, 0.0, 0.0)
                print(f"    refine_mask (val)   min/mean/max: {rmin:.4f}/{rmean:.4f}/{rmax:.4f}")
                print(f"    pred_err   (val)   min/mean/max: {pmin:.4f}/{pmean:.4f}/{pmax:.4f}")
                print(f"    err_target (val)   min/mean/max: {emin:.4f}/{emean:.4f}/{emax:.4f}")
        if mean_val < min_val_score:
            min_val_score = mean_val
            stop_epoch = 0
            best_model = copy.deepcopy(diffusion.state_dict())
            best_epoch = epoch
        else:
            stop_epoch += 1
            if stop_epoch > early_stop:
                break

    payload = {
        "diffusion": best_model,
        "diffusion_stats": {
            "mean": float(diffusion.residual_mean.item()),
            "std": float(diffusion.residual_std.item()),
            "scale": float(diffusion.residual_scale.item()),
        },
    }
    if uncertainty_head is not None:
        payload["uncertainty"] = copy.deepcopy(uncertainty_head.state_dict())
    payload["loss_history"] = {
        "train_diffusion": [float(x) for x in train_diff_loss_hist],
        "val_diffusion": [float(x) for x in val_diff_loss_hist],
        "train_total": [float(x) for x in train_total_loss_hist],
        "val_total": [float(x) for x in val_total_loss_hist],
    }
    return payload, best_epoch, train_loss_hist, val_loss_hist


def train_stage1(A_s, training_set_s, val_set_s, n_o_n_m, n_m, h, sp_degree,
                 bcc_ctx=None, cond_ctx=None, steps_per_epoch=None):
    if bcc_ctx is None:
        raise ValueError("bcc_ctx is required for DeMISTWithCond")
    notMap_sub = bcc_ctx["notMap_sub"]
    positive_select_sub = bcc_ctx["positive_select_sub"]
    negative_select_sub = bcc_ctx["negative_select_sub"]

    def build_model():
        return DeMISTWithCond(
            sp_degree, args.time_window, args.hidden_size, args.beta, testing=False,
            tcn_dropout=getattr(args, "tcn_dropout", 0.0),
            use_mm_qformer_sdgs=getattr(args, "use_mm_qformer_sdgs", False),
            semantic_embed_dim=(cond_ctx["embed_dim"] if (cond_ctx is not None and getattr(args, "use_mm_qformer_sdgs", False)) else None),
            mm_qformer_heads=getattr(args, "mm_qformer_heads", 4),
            mm_qformer_lambda=getattr(args, "mm_qformer_sdgs_lambda", 0.25),
        )

    def forward_fn(model, batch):
        multimodal_embed = None
        if getattr(args, "use_mm_qformer_sdgs", False) and cond_ctx is not None:
            multimodal_embed = cond_ctx["node_embed_obs"][batch["know_mask_list"]]
            multimodal_embed = multimodal_embed.unsqueeze(0).repeat(batch["Mf_inputs"].size(0), 1, 1)
        return model(
            batch["Mf_inputs"],
            batch["Mf_inputs_local_node"],
            batch["A_q"],
            batch["A_h"],
            batch["A_dynamic"],
            batch["khop_index"],
            batch["missing_mask"],
            notMap_sub,
            positive_select_sub,
            negative_select_sub,
            multimodal_embed=multimodal_embed,
        )

    def loss_fn(criterion, batch, X_res, spatial_loss, is_train):
        _ = is_train
        mask = torch.from_numpy(batch["inputs_omask"].astype('float32')).to(device)
        target = batch["outputs_f32"]
        return criterion(X_res * mask * batch["mask_predict"], target * mask * batch["mask_predict"]) + eta * spatial_loss

    return _train_stage1_common(
        A_s, training_set_s, val_set_s, n_o_n_m, n_m, h,
        build_model, forward_fn, loss_fn, steps_per_epoch=steps_per_epoch
    )


def train_stage2(stage1_model, A_s, training_set_s, val_set_s, n_o_n_m, n_m, h,
                 bcc_ctx=None, cond_ctx=None, steps_per_epoch=None, uncertainty_steps_per_epoch=None,
                 use_uncertainty=True):
    if bcc_ctx is None:
        raise ValueError("bcc_ctx is required for DeMISTWithCond")
    notMap_sub = bcc_ctx["notMap_sub"]
    positive_select_sub = bcc_ctx["positive_select_sub"]
    negative_select_sub = bcc_ctx["negative_select_sub"]

    def stats_fn(model, batch, cond_ctx_local):
        multimodal_embed = None
        if getattr(args, "use_mm_qformer_sdgs", False) and cond_ctx_local is not None:
            multimodal_embed = cond_ctx_local["node_embed_obs"][batch["know_mask_list"]]
            multimodal_embed = multimodal_embed.unsqueeze(0).repeat(batch["Mf_inputs"].size(0), 1, 1)
        x0_mean = model.encode(
            batch["Mf_inputs"],
            batch["Mf_inputs_local_node"],
            batch["A_q"],
            batch["A_h"],
            batch["A_dynamic"],
            batch["khop_index"],
            batch["missing_mask"],
            notMap_sub,
            positive_select_sub,
            negative_select_sub,
            multimodal_embed=multimodal_embed,
        )
        residual = batch["outputs_f32"] - x0_mean
        missing_idx = torch.tensor(batch["missing_mask"], device=device, dtype=torch.long)
        residual = residual.index_select(dim=2, index=missing_idx)
        if args.diffusion_target == "target":
            target = batch["outputs_f32"].index_select(dim=2, index=missing_idx)
            return target.reshape(-1)
        return residual.reshape(-1)

    def residual_prep_fn(model, batch, cond_ctx_local):
        multimodal_embed = None
        if getattr(args, "use_mm_qformer_sdgs", False) and cond_ctx_local is not None:
            multimodal_embed = cond_ctx_local["node_embed_obs"][batch["know_mask_list"]]
            multimodal_embed = multimodal_embed.unsqueeze(0).repeat(batch["Mf_inputs"].size(0), 1, 1)
        x0_mean = model.encode(
            batch["Mf_inputs"],
            batch["Mf_inputs_local_node"],
            batch["A_q"],
            batch["A_h"],
            batch["A_dynamic"],
            batch["khop_index"],
            batch["missing_mask"],
            notMap_sub,
            positive_select_sub,
            negative_select_sub,
            multimodal_embed=multimodal_embed,
        )
        residual = batch["outputs_f32"] - x0_mean
        cond_embed = None
        if _stage2_mm_cond_enabled(cond_ctx_local):
            cond_embed = cond_ctx_local["node_embed_obs"][batch["know_mask_list"]]
            cond_embed = cond_embed.unsqueeze(0).repeat(batch["Mf_inputs"].size(0), 1, 1)
        target = batch["outputs_f32"] if args.diffusion_target == "target" else residual
        return target, x0_mean, batch["mask_predict"], cond_embed

    return _train_stage2_common(
        stage1_model, A_s, training_set_s, val_set_s, n_o_n_m, n_m, h,
        stats_fn, residual_prep_fn, cond_ctx=cond_ctx, steps_per_epoch=steps_per_epoch,
        uncertainty_steps_per_epoch=uncertainty_steps_per_epoch,
        use_uncertainty=use_uncertainty,
        use_anchor_mask_cond=True
    )


def _run_eval_only(A, test_set, unknow_set, know_set, scaler_test, sp_degree, bcc_ctx, n_o_n_m):
    if not args.stage1_ckpt:
        raise ValueError("--stage1_ckpt is required when --eval_only is set.")
    if not args.stage2_ckpt:
        raise ValueError("--stage2_ckpt is required when --eval_only is set.")

    cond_ctx = _build_cond_ctx(args.dataset, know_set)
    stage1 = _load_stage1_model(args.stage1_ckpt, sp_degree, cond_ctx)
    stage2_model, uncertainty_head = _load_diffusion_stage2_model(args.stage2_ckpt, n_o_n_m, cond_ctx)

    eval_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = args.eval_out_dir or os.path.join(os.path.dirname(args.stage2_ckpt), f"eval_{eval_ts}")
    os.makedirs(out_dir, exist_ok=True)

    missing_zero = dataset not in {'NREL-PA', 'NYC'}
    stage1_eval = test_stage1(
        stage1, unknow_set, test_set, A, missing_zero, device, scaler_test, args.dataset,
        bcc_ctx=bcc_ctx, cond_ctx=cond_ctx, record_efficiency=args.record_efficiency
    )
    if args.record_efficiency:
        s1_MAE, s1_RMSE, _, _, _, s1_MRE, _, stage1_efficiency = stage1_eval
    else:
        s1_MAE, s1_RMSE, _, _, _, s1_MRE, _ = stage1_eval
        stage1_efficiency = None

    stage2_eval = test_two_stage(
        stage1, stage2_model, uncertainty_head, unknow_set, test_set, A, missing_zero, device, scaler_test, args.dataset,
        bcc_ctx=bcc_ctx, cond_ctx=cond_ctx,
        sample_num=1, sample_agg="mean",
        use_ddim=args.use_ddim, ddim_eta=args.ddim_eta,
        record_efficiency=args.record_efficiency,
    )
    if args.record_efficiency:
        MAE, RMSE, MAPE, MSE, CORR, MRE, R2, stage2_efficiency = stage2_eval
    else:
        MAE, RMSE, MAPE, MSE, CORR, MRE, R2 = stage2_eval
        stage2_efficiency = None

    result_payload = {
        "timestamp": eval_ts,
        "dataset": dataset,
        "stage2_model": "diffusion",
        "diffusion_target": args.diffusion_target,
        "stage1_ckpt": os.path.abspath(args.stage1_ckpt),
        "stage2_ckpt": os.path.abspath(args.stage2_ckpt),
        "stage1": {
            "mae": float(s1_MAE),
            "rmse": float(s1_RMSE),
            "mre": float(s1_MRE),
        },
        "stage2": {
            "mae": float(MAE),
            "rmse": float(RMSE),
            "mape": float(MAPE),
            "mse": float(MSE),
            "corr": float(CORR),
            "mre": float(MRE),
            "r2": float(R2),
        },
    }
    if stage1_efficiency is not None:
        result_payload["stage1"]["efficiency"] = stage1_efficiency
    if stage2_efficiency is not None:
        result_payload["stage2"]["efficiency"] = stage2_efficiency
    with open(os.path.join(out_dir, "eval_results.json"), "w") as f:
        json.dump(result_payload, f, indent=2)

    print("##############  Eval-Only Results ##############")
    print("Stage-1: MAE = ", s1_MAE, "RMSE = ", s1_RMSE, "MRE = ", s1_MRE)
    print("Stage-2: MAE = ", MAE, "RMSE = ", RMSE, "MRE = ", MRE)
    print("Outputs saved to:", out_dir)


if __name__ == "__main__":
    A, X, training_set, val_set, test_set, unknow_set, full_set, know_set, training_set_s, \
        val_set_s, A_s, scaler_observed_nodes, scaler_test, sp_degree, sp_degree_full, temp_file, bcc_ctx = load_data(
            args.dataset, args.mu, need_bcc=True)

    cond_ctx = _build_cond_ctx(args.dataset, know_set)
    n_o_n_m = X.shape[0] - int(X.shape[0] * missing_rate)
    h = args.time_window
    n_m = int(X.shape[0] * missing_rate)
    stage2_steps_per_epoch = args.stage2_steps_per_epoch if args.stage2_steps_per_epoch is not None else (50 if dataset == "TZ-JUNCTION" else None)

    if args.eval_only:
        _run_eval_only(A, test_set, unknow_set, know_set, scaler_test, sp_degree, bcc_ctx, n_o_n_m)
        sys.exit(0)

    os.makedirs(f'checkpoints/{temp_file}', exist_ok=True)

    avg_MAE = []
    avg_RMSE = []
    avg_R2 = []
    avg_CORR = []
    avg_MRE = []
    avg_S1_MAE = []
    avg_S1_RMSE = []
    avg_S1_MRE = []

    exp_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = f'checkpoints/{temp_file}/exp_{exp_ts}'
    os.makedirs(exp_dir, exist_ok=True)

    for run_idx in range(num_run):
        run_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = f'{exp_dir}/run{run_idx + 1}'
        os.makedirs(run_dir, exist_ok=True)
        print(f"Run {run_idx + 1}/{num_run}")

        s1_MAE = None
        s1_RMSE = None
        s1_MRE = None
        if not args.stage2_only:
            stage1_steps_per_epoch = 20 if dataset == "TZ-JUNCTION" else None
            stage1_state, stage1_best_epoch, stage1_train_hist, stage1_val_hist = train_stage1(
                A_s, training_set_s, val_set_s, n_o_n_m, n_m, h, sp_degree,
                bcc_ctx=bcc_ctx, cond_ctx=cond_ctx, steps_per_epoch=stage1_steps_per_epoch)
            stage1_path = f'{run_dir}/{stage1_model_name}_stage1_{dataset}_epoch_{stage1_best_epoch}.pth'
            torch.save(stage1_state, stage1_path)
        else:
            stage1_path = args.stage1_ckpt
            if not stage1_path:
                raise ValueError("--stage1_ckpt is required when --stage2_only is set.")

        if args.stage1_only:
            print("Stage-1 only mode; skipping stage-2 training.")
            stage1 = DeMISTWithCond(
                sp_degree, args.time_window, args.hidden_size, args.beta, testing=True,
                tcn_dropout=getattr(args, "tcn_dropout", 0.0),
                use_mm_qformer_sdgs=getattr(args, "use_mm_qformer_sdgs", False),
                semantic_embed_dim=(cond_ctx["embed_dim"] if (cond_ctx is not None and getattr(args, "use_mm_qformer_sdgs", False)) else None),
                mm_qformer_heads=getattr(args, "mm_qformer_heads", 4),
                mm_qformer_lambda=getattr(args, "mm_qformer_sdgs_lambda", 0.25),
            )
            stage1.load_state_dict(torch.load(stage1_path))
            stage1 = stage1.to(device)
            stage1.eval()

            if dataset not in {'NREL-PA', 'NYC'}:
                s1_MAE, s1_RMSE, _, _, _, s1_MRE, _ = test_stage1(
                    stage1, unknow_set, test_set, A, True, device, scaler_test, args.dataset,
                    bcc_ctx=bcc_ctx, cond_ctx=cond_ctx)
            else:
                s1_MAE, s1_RMSE, _, _, _, s1_MRE, _ = test_stage1(
                    stage1, unknow_set, test_set, A, False, device, scaler_test, args.dataset,
                    bcc_ctx=bcc_ctx, cond_ctx=cond_ctx)
            print("##############  Stage-1 Results ##############")
            print("MAE = ", s1_MAE, "RMSE = ", s1_RMSE, "MRE = ", s1_MRE)
            avg_S1_MAE.append(s1_MAE)
            avg_S1_RMSE.append(s1_RMSE)
            avg_S1_MRE.append(s1_MRE)

            result_payload = {
                "run": run_idx + 1,
                "timestamp": run_ts,
                "dataset": dataset,
                "stage2_model": None,
                "diffusion_target": None,
                "stage1": {
                    "mae": float(s1_MAE),
                    "rmse": float(s1_RMSE),
                    "mre": float(s1_MRE),
                    "ckpt": os.path.basename(stage1_path),
                },
                "stage2": {
                    "mae": None,
                    "rmse": None,
                    "mre": None,
                    "ckpt": None,
                },
            }
            with open(f"{run_dir}/results.json", "w") as f:
                json.dump(result_payload, f, indent=2)
            continue

        stage1 = _load_stage1_model(stage1_path, sp_degree, cond_ctx)

        if not args.stage2_only:
            if dataset not in {'NREL-PA', 'NYC'}:
                s1_MAE, s1_RMSE, _, _, _, s1_MRE, _ = test_stage1(
                    stage1, unknow_set, test_set, A, True, device, scaler_test, args.dataset,
                    bcc_ctx=bcc_ctx, cond_ctx=cond_ctx)
            else:
                s1_MAE, s1_RMSE, _, _, _, s1_MRE, _ = test_stage1(
                    stage1, unknow_set, test_set, A, False, device, scaler_test, args.dataset,
                    bcc_ctx=bcc_ctx, cond_ctx=cond_ctx)
            print("##############  Stage-1 Results ##############")
            print("MAE = ", s1_MAE, "RMSE = ", s1_RMSE, "MRE = ", s1_MRE)
            avg_S1_MAE.append(s1_MAE)
            avg_S1_RMSE.append(s1_RMSE)
            avg_S1_MRE.append(s1_MRE)

        stage2_state, stage2_best_epoch, stage2_train_hist, stage2_val_hist = train_stage2(
            stage1, A_s, training_set_s, val_set_s, n_o_n_m, n_m, h,
            bcc_ctx=bcc_ctx, cond_ctx=cond_ctx, steps_per_epoch=stage2_steps_per_epoch,
            uncertainty_steps_per_epoch=None,
            use_uncertainty=not args.no_uncertainty)
        stage2_path = f'{run_dir}/DiffSTG_{dataset}_epoch_{stage2_best_epoch}.pth'
        torch.save(stage2_state, stage2_path)

        stage2_model, uncertainty_head = _load_diffusion_stage2_model(stage2_path, n_o_n_m, cond_ctx)

        missing_zero = dataset not in {'NREL-PA', 'NYC'}
        MAE, RMSE, MAPE, MSE, CORR, MRE, R2 = test_two_stage(
            stage1, stage2_model, uncertainty_head, unknow_set, test_set, A, missing_zero, device, scaler_test, args.dataset,
            bcc_ctx=bcc_ctx, cond_ctx=cond_ctx,
            sample_num=5, sample_agg="mean",
            use_ddim=args.use_ddim, ddim_eta=args.ddim_eta)

        print("##############  Results ##############")
        print("MAE = ", MAE, "RMSE = ", RMSE, "MRE = ", MRE)

        result_payload = {
            "run": run_idx + 1,
            "timestamp": run_ts,
            "dataset": dataset,
            "stage2_model": "diffusion",
            "diffusion_target": args.diffusion_target,
            "stage1": {
                "mae": float(s1_MAE) if not args.stage2_only else None,
                "rmse": float(s1_RMSE) if not args.stage2_only else None,
                "mre": float(s1_MRE) if not args.stage2_only else None,
                "ckpt": os.path.basename(stage1_path) if not args.stage2_only else None,
            },
            "stage2": {
                "mae": float(MAE),
                "rmse": float(RMSE),
                "mre": float(MRE),
                "ckpt": os.path.basename(stage2_path),
            },
        }
        with open(f"{run_dir}/results.json", "w") as f:
            json.dump(result_payload, f, indent=2)

        avg_MAE.append(MAE)
        avg_RMSE.append(RMSE)
        avg_R2.append(R2)
        avg_CORR.append(CORR)
        avg_MRE.append(MRE)

    if not args.stage1_only:
        print('-' * 20)
        print("Number of runs:", num_run)
        print('-' * 20)
        print("#### Result:")
        print("MAE: ", np.mean(avg_MAE), "std:", np.std(avg_MAE))
        print("RMSE: ", np.mean(avg_RMSE), "std:", np.std(avg_RMSE))
        print("MRE: ", np.mean(avg_MRE), "std:", np.std(avg_MRE))
        summary = {
            "dataset": dataset,
            "timestamp": exp_ts,
            "num_runs": num_run,
            "mae_mean": float(np.mean(avg_MAE)),
            "mae_std": float(np.std(avg_MAE)),
            "rmse_mean": float(np.mean(avg_RMSE)),
            "rmse_std": float(np.std(avg_RMSE)),
            "mre_mean": float(np.mean(avg_MRE)),
            "mre_std": float(np.std(avg_MRE)),
            "stage1_mae_mean": float(np.mean(avg_S1_MAE)) if avg_S1_MAE else None,
            "stage1_mae_std": float(np.std(avg_S1_MAE)) if avg_S1_MAE else None,
            "stage1_rmse_mean": float(np.mean(avg_S1_RMSE)) if avg_S1_RMSE else None,
            "stage1_rmse_std": float(np.std(avg_S1_RMSE)) if avg_S1_RMSE else None,
            "stage1_mre_mean": float(np.mean(avg_S1_MRE)) if avg_S1_MRE else None,
            "stage1_mre_std": float(np.std(avg_S1_MRE)) if avg_S1_MRE else None,
        }
        with open(f"{exp_dir}/summary.json", "w") as f:
            json.dump(summary, f, indent=2)
    else:
        print('-' * 20)
        print("Number of stage-1-only runs:", num_run)
        print('-' * 20)
        print("#### Stage-1 Result:")
        print("MAE: ", np.mean(avg_S1_MAE), "std:", np.std(avg_S1_MAE))
        print("RMSE: ", np.mean(avg_S1_RMSE), "std:", np.std(avg_S1_RMSE))
        print("MRE: ", np.mean(avg_S1_MRE), "std:", np.std(avg_S1_MRE))
        summary = {
            "dataset": dataset,
            "timestamp": exp_ts,
            "num_runs": num_run,
            "mae_mean": None,
            "mae_std": None,
            "rmse_mean": None,
            "rmse_std": None,
            "mre_mean": None,
            "mre_std": None,
            "stage1_mae_mean": float(np.mean(avg_S1_MAE)) if avg_S1_MAE else None,
            "stage1_mae_std": float(np.std(avg_S1_MAE)) if avg_S1_MAE else None,
            "stage1_rmse_mean": float(np.mean(avg_S1_RMSE)) if avg_S1_RMSE else None,
            "stage1_rmse_std": float(np.std(avg_S1_RMSE)) if avg_S1_RMSE else None,
            "stage1_mre_mean": float(np.mean(avg_S1_MRE)) if avg_S1_MRE else None,
            "stage1_mre_std": float(np.std(avg_S1_MRE)) if avg_S1_MRE else None,
        }
        with open(f"{exp_dir}/summary.json", "w") as f:
            json.dump(summary, f, indent=2)
