import argparse
import functools


def get_args():
    """
    Build and parse default arguments
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="TZ-JUNCTION", help="select from [METR-LA, PEMS-BAY, PEMS03, PEMS04, TZ-JUNCTION, AIR36, TERRA, TERRA-CH, NREL-PA, USHCN]")
    parser.add_argument("--partition", type=str, default="6/2/2")
    parser.add_argument("--virtual_node_rate", type=float, default=0.25)
    parser.add_argument("--time_window", type=int, default=24)
    parser.add_argument("--use_llava_cond", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument("--llava_img_embed_path", type=str, default="auto",
                        help="Path to LLaVA image embedding (.npy) in node order")
    parser.add_argument("--llava_txt_embed_path", type=str, default="auto",
                        help="Path to LLaVA text embedding (.npy) in node order")
    parser.add_argument("--nyc_data_path", type=str, default="datasets/nyc/nyc_taxi_flow_matrix.npy",
                        help="NYC data matrix path; supports [T,N,C] taxi flow and [T,N] single-channel crime/service")
    parser.add_argument("--nyc_min_mean", type=float, default=1.0,
                        help="Filter NYC areas whose mean is below this threshold after NYC data loading")

    parser.add_argument('--store_path', type=str, default='model_files/', help="model file storage path")

    # Optimizer param
    parser.add_argument('--learning_rate', type=float, default=0.0005)
    parser.add_argument('--stage2_learning_rate', type=float, default=0.0001, help="Learning rate for stage-2 diffusion")
    parser.add_argument('--clip', type=float, default=5.0, help="Gradient clip")

    # Trainer params
    parser.add_argument('--epochs', type=int, default=300, help="Training epochs")
    parser.add_argument('--stage1_epochs', type=int, default=300, help="Stage-1 epochs (defaults to --epochs)")
    parser.add_argument('--stage2_epochs', type=int, default=300, help="Stage-2 epochs (defaults to --epochs if set to None)")
    parser.add_argument('--uncertainty_epochs', type=int, default=200,
                        help="UncertaintyHead pretraining epochs before stage-2 training")
    parser.add_argument('--batch_size', type=int, default=32, help="Training epochs")
    parser.add_argument('--device', type=str, default="cuda:0", help='CUDA Visible Devices')
    parser.add_argument('--seed', type=int, default=0, help="Controlling the distribution of virtual nodes")
    parser.add_argument('--num_run', type=int, default=5, help="Number of experiments")
    parser.add_argument('--stage1_only', action="store_true", help="Only train stage-1 kriging model")
    parser.add_argument('--stage2_only', action="store_true", help="Only train the selected stage-2 refinement model")
    parser.add_argument('--eval_only', action="store_true", help="Only evaluate saved stage-1 and stage-2 checkpoints")
    parser.add_argument('--stage1_ckpt', type=str, default="", help="Path to stage-1 checkpoint for stage-2 training")
    parser.add_argument('--stage2_ckpt', type=str, default="", help="Path to saved stage-2 checkpoint for evaluation")
    parser.add_argument('--eval_out_dir', type=str, default="", help="Directory to store evaluation-only outputs")
    parser.add_argument('--record_efficiency', action="store_true",
                        help="Record inference latency, FLOPs, parameter count, and peak memory during evaluation")
    parser.add_argument('--stage2_steps_per_epoch', type=int, default=None, help="Stage-2 steps per epoch (overrides default)")
    parser.add_argument('--disable_stage2_mm_cond', action="store_true",
                        help="Disable stage-2 multimodal conditioning while keeping stage-1 multimodal graph enhancement available")

    # Diffusion params (temporal stage-2)
    parser.add_argument('--diffusion_steps', type=int, default=50, help="Diffusion steps for stage-2")
    parser.add_argument('--sample_steps', type=int, default=25, help="Sampling steps for stage-2")
    parser.add_argument('--beta_start', type=float, default=1e-4, help="Diffusion beta start")
    parser.add_argument('--beta_end', type=float, default=0.02, help="Diffusion beta end")
    parser.add_argument('--use_ddim', action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument('--ddim_eta', type=float, default=0.0, help="DDIM eta (0 = deterministic)")
    parser.add_argument('--residual_scale', type=float, default=1, help="Scale residuals for diffusion training/inference")
    parser.add_argument('--no_uncertainty', action="store_true", help="Disable uncertainty head and refined mask in stage-2")
    parser.add_argument('--diffusion_target', type=str, default="residual", choices=["residual", "target"],
                        help="Train diffusion to predict residual (truth - stage1) or full target")
    parser.add_argument('--refine_tau', type=float, default=0.5, help="Temperature for refined_mask sigmoid (lower = sharper)")
    parser.add_argument('--u_huber_delta', type=float, default=0.01, help="Huber delta for uncertainty loss")
    parser.add_argument('--u_var_lambda', type=float, default=0.1, help="Variance penalty weight for uncertainty loss")
    parser.add_argument('--u_var_floor', type=float, default=1e-6, help="Minimum variance target for pred_err")
    # Model params
    parser.add_argument('--mu', type=float, default=0.0, help="Control the BCCs sparsity")
    parser.add_argument('--eta', type=float, default=0.01, help="Trade-off param of VCCL")
    parser.add_argument('--beta', type=float, default=0.1, help="Drop edge rate for each virtual node")
    parser.add_argument('--hidden_size', type=int, default=64, help="Hidden dimension")
    parser.add_argument("--use_tcn_temporal", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument("--tcn_dropout", type=float, default=0.0,
                        help="Dropout for TCN temporal encoder")
    parser.add_argument("--use_mm_qformer_sdgs", action="store_true", default=True, help=argparse.SUPPRESS)
    parser.add_argument("--mm_qformer_sdgs_lambda", type=float, default=0.25,
                        help="Fusion weight for semantic similarity in SDGS edge reweighting")
    parser.add_argument("--mm_qformer_heads", type=int, default=4,
                        help="Attention heads for the mini QFormer conditioner")
    parser.add_argument("--knn_k", type=int, default=5,
                        help="Top-k neighbors for KNN baseline")
    parser.add_argument("--increase_k", type=int, default=15,
                        help="Top-k neighbors for INCREASE baseline")

    use_default = True
    if use_default:
        args, _ = parser.parse_known_args()

        dataset_args_map = {
            "PEMS03": DEFAULT_PEMS03_args,
            "PEMS04": DEFAULT_PEMS04_args,
            "TZ-JUNCTION": DEFAULT_PEMS04_args,
            "METR-LA": DEFAULT_LA_args,
            "PEMS-BAY": DEFAULT_BAY_args,
            "AIR36": DEFAULT_AIR36_args,
            "TERRA": DEFAULT_TERRA_args,
            "TERRA-CH": DEFAULT_TERRA_args,
            "NREL-PA": DEFAULT_NREL_PA_args,
            "USHCN": DEFAULT_USHCN_args,
        }

        custom_args = dataset_args_map.get(args.dataset, {})
        parser.set_defaults(**custom_args)

    args = parser.parse_args()

    return args


# Specific args

DEFAULT_PEMS03_args = {
    "mu": 0.0,
    "eta": 0.01,
}

DEFAULT_PEMS04_args = {
    "mu": 0.0,
    "eta": 0.01,
}

DEFAULT_LA_args = {
    "mu": 0.9,
    "eta": 0.01,
    "beta":0.1,
}

DEFAULT_BAY_args = {
    "mu": 0.7,
    "eta": 0.007,
    "beta":0.1,
}

DEFAULT_AIR36_args = {
    "mu": 0.7,
    "eta": 0.01,
    "beta":0.1,
}

DEFAULT_TERRA_args = {
    "mu": 0.7,
    "eta": 0.01,
    "beta":0.1,
}

DEFAULT_NREL_PA_args = {
    "mu": 0.85,
    "eta": 0.001,
    "beta":0.1,
}

DEFAULT_USHCN_args = {
    "mu": 0.9,
    "eta": 0.001,
    "beta":0.1,
}


if __name__ == "__main__":
    args = get_args()
    print(args.mu)
