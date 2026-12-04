import torch
from torch import nn
import numpy as np
import random


from utils.utils import *
from networks.Kriging_model import DeMIST
from utils.numpy_metrics import *
from utils.BCC_subgraph import get_BBC

from utils.utils import StandardScaler

import time
import copy
from tqdm import tqdm
import os
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")



def get_missing_node_one_HOP(khop_list, Adj, missing_mask, dataset):
    """
    - PEMS0*/METR-LA/PEMS-BAY: direction="both";
    - AIR36/AIR437/NREL*/SEA-LOOP: direction="in";
    """
    if dataset in ["METR-LA", "PEMS-BAY", "PEMS04", "PEMS03"]:
        direction = "both"
    else:
        direction = "in"

    khop = torch.tensor(khop_list, requires_grad=False)
    missing_mask = torch.tensor(list(missing_mask), requires_grad=False)
    Adj = torch.tensor(Adj, requires_grad=False)
    
    if direction == "out":
        rows = Adj[missing_mask]
    elif direction == "in":
        rows = Adj[:, missing_mask].T 
    elif direction == "both":
        rows_out = Adj[missing_mask]
        rows_in = Adj[:, missing_mask].T
        rows = rows_out + rows_in
    
    non_zero_indices = rows.nonzero(as_tuple=True)
    khop[non_zero_indices[1]] = 1
    khop[missing_mask] = 0

    return khop


def test_kriging(KrigModel, unknow_set, test_set, A_s, Missing0, device, 
               scaler_test, dataset, BBC_full, notMap_full, positive_select_full, negative_select_full,
               visualize=False, vis_output="kriging_test_vis.png", vis_num_nodes=6, vis_plot_len=120, vis_seed=0,
               vis_num_plots=5):

    test_data = test_set
    unknow_set = set(unknow_set)
    time_dim = KrigModel.time_window
    test_omask = np.ones(test_data.shape)

    if Missing0 == True:
        test_omask[test_data == 0] = 0

    test_inputs = (test_data * test_omask).astype('float32')
    test_inputs_s = test_inputs
   
    missing_index = np.ones(np.shape(test_data))
    missing_index[:, list(unknow_set)] = 0
    missing_index_s = missing_index
    
    o = np.zeros([test_data.shape[0]//time_dim*time_dim, test_inputs_s.shape[1]])
    
    for i in range(0, test_data.shape[0]//time_dim*time_dim, time_dim):
        inputs = test_inputs_s[i:i+time_dim, :]
        missing_inputs = missing_index_s[i:i+time_dim, :]
        T_inputs = inputs*missing_inputs

        T_inputs = T_inputs
        T_inputs = np.expand_dims(T_inputs, axis = 0)
        T_inputs = torch.from_numpy(T_inputs.astype('float32')).to(device)

        A_q2 = torch.from_numpy((calculate_random_walk_matrix(A_s).T).astype('float32')).to(device)
        A_h2 = torch.from_numpy((calculate_random_walk_matrix(A_s.T).T).astype('float32')).to(device)

        khop_list = [0 for i in range(0, A_s.shape[0])]

        khop = get_missing_node_one_HOP(khop_list, A_s, unknow_set, dataset)
        khop_index = khop
        khop = khop.bool()

        unobserved_nodes_BBC = BBC_full[list(unknow_set)]
        unobserved_nodes_BBC = torch.from_numpy(unobserved_nodes_BBC)

        local_node = torch.tensor(T_inputs).to(device)
        local_node = local_node[:, :, khop]

        local_node = local_node.to(device)

        imputation, _ = KrigModel(T_inputs, local_node, A_q2, A_h2, A_s,
                                khop_index, list(unknow_set), notMap_full,
                                positive_select_full, negative_select_full)  #Obtain the reconstruction
            
        imputation = imputation.detach().cpu().numpy()
        o[i:i+time_dim, :] = imputation[0, :, :]
    
        o = o

    truth = test_inputs_s[0:test_set.shape[0]//time_dim*time_dim]
    o[missing_index_s[0:test_set.shape[0]//time_dim*time_dim] == 1] =\
          truth[missing_index_s[0:test_set.shape[0]//time_dim*time_dim] == 1]
    
    truth = scaler_test.inverse_transform(truth)
    o = scaler_test.inverse_transform(o)

    test_mask =  1 - missing_index_s[0:test_set.shape[0]//time_dim*time_dim]

    if Missing0 == True:
        test_mask[truth == 0] = 0
        o[truth == 0] = 0
    

    MAE = masked_mae(o, truth, test_mask)
    RMSE = masked_rmse(o, truth, test_mask)
    MAPE = masked_mape(o, truth, test_mask)
    MSE = masked_mse(o, truth, test_mask)
    R2 = masked_r2(o, truth, test_mask)
    MRE = masked_mre(o, truth, test_mask)
    CORR = masked_corr_coefficient(o, truth, test_mask)

    if visualize:
        rng = np.random.RandomState(vis_seed)
        unknow_list = list(unknow_set)
        if len(unknow_list) > 0:
            plot_len = min(vis_plot_len, o.shape[0])
            t_axis = np.arange(plot_len)
            os.makedirs(os.path.dirname(vis_output) or ".", exist_ok=True)
            base, ext = os.path.splitext(vis_output)
            ext = ext or ".png"
            for plot_idx in range(vis_num_plots):
                rng.shuffle(unknow_list)
                node_indices = unknow_list[:min(vis_num_nodes, len(unknow_list))]
                fig, axes = plt.subplots(len(node_indices), 1, figsize=(12, 2.5 * len(node_indices)), sharex=True)
                if len(node_indices) == 1:
                    axes = [axes]
                for ax, node_idx in zip(axes, node_indices):
                    ax.plot(t_axis, truth[:plot_len, node_idx], label="Truth", linewidth=1.5)
                    ax.plot(t_axis, o[:plot_len, node_idx], label="Pred", linewidth=1.2)
                    ax.set_title(f"Node {node_idx}")
                    ax.grid(True, alpha=0.3)
                axes[-1].set_xlabel("Time")
                axes[0].legend(loc="upper right")
                plt.tight_layout()
                out_path = f"{base}_{plot_idx + 1}{ext}"
                plt.savefig(out_path, dpi=200)
                plt.close(fig)

    return MAE, RMSE, MAPE, MSE, CORR, MRE, R2
