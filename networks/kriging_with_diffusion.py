import torch
from torch import nn
from networks.Kriging_model import DeMIST
from einops import rearrange


class Stage1MMQFormer(nn.Module):
    def __init__(self, embed_dim, hidden_dim, heads=4, dropout=0.1):
        super().__init__()
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(embed_dim, hidden_dim)
        self.v_proj = nn.Linear(embed_dim, hidden_dim)
        self.self_attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True, dropout=dropout)
        self.cross_attn = nn.MultiheadAttention(hidden_dim, heads, batch_first=True, dropout=dropout)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim * 4),
            nn.GELU(),
            nn.Linear(hidden_dim * 4, hidden_dim),
        )
        self.norm1 = nn.LayerNorm(hidden_dim)
        self.norm2 = nn.LayerNorm(hidden_dim)
        self.norm3 = nn.LayerNorm(hidden_dim)

    def forward(self, node_embed, query_state, missing_index):
        # node_embed: (B, V, E), query_state: (B, D)
        q = self.q_proj(query_state).unsqueeze(1)
        q_self = self.self_attn(q, q, q)[0]
        q = self.norm1(q + q_self)

        k = self.k_proj(node_embed)
        v = self.v_proj(node_embed)

        V = node_embed.size(1)
        key_padding_mask = torch.zeros(q.size(0), V, device=node_embed.device, dtype=torch.bool)
        key_padding_mask[:, missing_index] = True

        q_cross = self.cross_attn(q, k, v, key_padding_mask=key_padding_mask)[0]
        q = self.norm2(q + q_cross)
        q = self.norm3(q + self.ffn(q))
        return q.squeeze(1)


class DeMISTWithCond(DeMIST):
    def __init__(self, sp_degree, time_window, hidden_size, drop_percent, testing=False,
                 tcn_dropout=0.0, use_mm_qformer_sdgs=True, semantic_embed_dim=None,
                 mm_qformer_heads=4, mm_qformer_lambda=0.25):
        super().__init__(
            sp_degree, time_window, hidden_size, drop_percent, testing=testing,
            tcn_dropout=tcn_dropout,
        )
        self.use_mm_qformer_sdgs = use_mm_qformer_sdgs and semantic_embed_dim is not None
        self.mm_qformer_lambda = mm_qformer_lambda
        self.semantic_qformer = None
        if self.use_mm_qformer_sdgs:
            self.semantic_qformer = Stage1MMQFormer(
                embed_dim=semantic_embed_dim,
                hidden_dim=self.d_hidden,
                heads=mm_qformer_heads,
            )

    @staticmethod
    def _pool_query_state(imputation):
        return imputation.mean(dim=2)

    def _forward_wo_rscl(self, x_global, x_local, A_q, A_h, A_ori, khop_index,
                         missing_mask, notMap, positive_select, negative_select,
                         multimodal_embed=None):
        _ = negative_select
        _, _, n = x_global.size()

        _x_global = x_global.unsqueeze(-1)
        imputation = self.relu(self.fc_start(_x_global))
        imputation = rearrange(imputation, 'b s n d -> b d s n')

        imputation = self.time_enhance_1(imputation, x_local, khop_index)
        imputation = rearrange(imputation, 'b d s n -> b d n s')
        imputation = self.GNN1(imputation, [A_q, A_h])
        imputation = imputation.permute(0, 1, 3, 2)

        imputation_drop_edge = imputation
        imputation = self.time_enhance_2(imputation, x_local, khop_index)

        A_q_2, A_h_2 = self.SDGS(
            A_ori, missing_mask, imputation_drop_edge,
            positive_select, notMap, n, device=x_global.device,
            multimodal_embed=multimodal_embed,
        )

        imputation = rearrange(imputation, 'b d s n -> b d n s')
        if A_q_2 is None:
            imputation = self.leaky_relu1(self.GNN2(imputation, [A_q, A_h]))
        else:
            imputation = self.leaky_relu1(self.GNN2(imputation, [A_q_2, A_h_2]))

        imputation = imputation.permute(0, 2, 3, 1)  # b n s d
        result = self.final_linear2(self.final_linear1(imputation)).squeeze(-1).permute(0, 2, 1)
        return result, imputation

    def forward(self, x_global, x_local, A_q, A_h, A_ori, khop_index,
                missing_mask, notMap, positive_select, negative_select,
                multimodal_embed=None):
        result, _ = self._forward_wo_rscl(
            x_global, x_local, A_q, A_h, A_ori, khop_index,
            missing_mask, notMap, positive_select, negative_select,
            multimodal_embed=multimodal_embed,
        )
        return result, 0

    def encode(self, x_global, x_local, A_q, A_h, A_ori, khop_index,
               missing_mask, notMap, positive_select, negative_select,
               return_imputation=False, return_query_state=False,
               multimodal_embed=None):
        result, imputation = self._forward_wo_rscl(
            x_global, x_local, A_q, A_h, A_ori, khop_index,
            missing_mask, notMap, positive_select, negative_select,
            multimodal_embed=multimodal_embed,
        )
        query_state = self._pool_query_state(imputation) if return_query_state else None
        if return_imputation and return_query_state:
            return result, imputation, query_state
        if return_imputation:
            return result, imputation
        if return_query_state:
            return result, query_state
        return result

    def SDGS(self, A_ori, missing_mask, imputation, positive_select, notMap, n, device="cuda:0",
             multimodal_embed=None):
        A_ori = torch.from_numpy(A_ori).float().to(device)

        if self.sp_degree > 1:
            A_temp = A_ori.detach()

            if self.testing:
                current_drop_percentage = self.drop_percent * 1.2
            else:
                current_drop_percentage = self.drop_percent

            hidden_summary = imputation.mean(dim=2).permute(0, 2, 1)  # (B, N, D)

            for missing_index in missing_mask:
                if missing_index not in notMap:
                    imputation_h_i = imputation[:, :, :, missing_index].unsqueeze(-1).expand(-1, -1, -1, n)
                    imputation_h_j = imputation
                    cos_sim_imputation = nn.functional.cosine_similarity(imputation_h_i, imputation_h_j)
                    cos_sim_imputation = self.reduce_dim1(cos_sim_imputation.permute(0, 2, 1)).squeeze(-1)

                    # The base edge score now depends only on dynamic imputation similarity.
                    # This weakens the dominance of BCC-derived spatial prototypes and makes
                    # multimodal semantics the main non-temporal signal in edge modulation.
                    edge_weight = torch.mean(cos_sim_imputation.detach(), dim=0, keepdim=True)

                    if self.use_mm_qformer_sdgs and multimodal_embed is not None and self.semantic_qformer is not None:
                        semantic_proto = self.semantic_qformer(
                            multimodal_embed,
                            hidden_summary[:, missing_index, :],
                            missing_index,
                        )
                        semantic_sim = nn.functional.cosine_similarity(
                            semantic_proto.unsqueeze(1).expand(-1, n, -1),
                            hidden_summary,
                            dim=-1,
                        )
                        semantic_sim = torch.mean(semantic_sim, dim=0, keepdim=True)
                        edge_weight = (1 - self.mm_qformer_lambda) * edge_weight + self.mm_qformer_lambda * semantic_sim

                    non_self_loop = [True for _ in range(n)]
                    non_self_loop[missing_index] = False
                    non_self_loop = torch.tensor(non_self_loop).to(device=device)

                    current_node_out_edges = (A_temp[missing_index] > 0) & non_self_loop
                    current_node_out_edges_num = current_node_out_edges.sum()
                    drop_edges_num = int(current_node_out_edges_num * current_drop_percentage)

                    if drop_edges_num:
                        _, edge_weight_sorted_index = torch.sort(edge_weight)
                        current_node_out_edges_index = torch.where(current_node_out_edges)[0]
                        max_value = edge_weight.max() + 1
                        edge_weight_temp = edge_weight.clone().squeeze(0)
                        edge_weight_temp[current_node_out_edges == False] = max_value
                        _, edge_weight_sorted_index = torch.sort(edge_weight_temp)
                        edge_weight_sorted_index = edge_weight_sorted_index[0:drop_edges_num]
                        A_temp[missing_index, edge_weight_sorted_index] += -float('inf')

                    current_node_in_edges = (A_temp[:, missing_index] > 0) & non_self_loop
                    current_node_in_edges_num = current_node_in_edges.sum()
                    drop_edges_num = int(current_node_in_edges_num * current_drop_percentage)

                    if drop_edges_num:
                        edge_weight_temp = edge_weight.clone().squeeze(0)
                        max_value = edge_weight.max() + 1
                        edge_weight_temp[current_node_in_edges == False] = max_value
                        _, edge_weight_sorted_index = torch.sort(edge_weight_temp)
                        edge_weight_sorted_index = edge_weight_sorted_index[0:drop_edges_num]
                        A_temp[edge_weight_sorted_index, missing_index] += -float('inf')

            A_ori = A_temp
            A_ori[torch.isinf(A_ori)] = 0.00001
            A_q_2 = self.calculate_random_walk_matrix(A_ori)
            A_h_2 = self.calculate_random_walk_matrix(A_ori)

            return A_q_2, A_h_2

        return None, None
