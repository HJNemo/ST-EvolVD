import os
import torch
import random
import numpy as np
import pandas as pd
from torch import nn
from pathlib import Path
from typing import List, Dict
import torch.nn.functional as F
from torch_geometric.data import Dataset, Data
from torch_geometric.nn import RGCNConv, global_max_pool

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ['PYTHONHASHSEED'] = str(seed)

def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % 2 ** 32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def load_history_features_from_csv(csv_paths: List[str], max_history_ver=11, ablate_feature=None) -> Dict[
    str, torch.Tensor]:
    feature_map = {}
    print(f"Loading historical feature CSV files: {csv_paths}")
    if ablate_feature:
        print(f"Masking: {ablate_feature}")

    metrics = ['ins', 'del', 'cc', 'scatter', 'time']

    for path in csv_paths:
        if not os.path.exists(path):
            print(f"Warning: CSV file not found: {path}, skipping")
            continue
        try:
            df = pd.read_csv(path)
            df['id'] = df['id'].astype(str)

            for _, row in df.iterrows():
                seq_list = []
                for v in range(1, max_history_ver + 1):
                    vals = []
                    for m in metrics:
                        if m == ablate_feature:
                            vals.append(0.0)
                        else:
                            col_name = f"feat_v{v}_{m}"
                            if col_name in df.columns:
                                vals.append(float(row[col_name]))
                            else:
                                vals.append(0.0)
                    seq_list.append(vals)
                tensor_seq = torch.tensor(np.array(seq_list), dtype=torch.float)
                feature_map[row['id']] = tensor_seq
        except Exception as e:
            print(f"Error reading CSV file {path}: {e}")

    return feature_map


class VulnerabilityDataset(Dataset):
    def __init__(self, root, csv_paths=None, max_history_ver=11, ablate_feature=None, transform=None,
                 pre_transform=None):
        self.pt_files = sorted(list(Path(root).glob("*.pt")), key=lambda p: int(p.stem))
        self.history_map = {}
        if csv_paths:
            self.history_map = load_history_features_from_csv(csv_paths, max_history_ver=max_history_ver,
                                                              ablate_feature=ablate_feature)
        super().__init__(root, transform, pre_transform)
    @property
    def raw_file_names(self) -> List[str]:
        return [p.name for p in self.pt_files]

    @property
    def processed_file_names(self) -> List[str]:
        return [p.name for p in self.pt_files]

    def len(self) -> int:
        return len(self.pt_files)

    def get(self, idx: int) -> Data:
        file_path = self.pt_files[idx]
        data = torch.load(file_path, weights_only=False)
        sample_id = file_path.stem

        if sample_id in self.history_map:
            hist_feat = self.history_map[sample_id]
        else:
            hist_feat = torch.zeros((3, 5), dtype=torch.float)

        data.history_x = hist_feat.T.unsqueeze(0)
        return data

class HistoryTransformer(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=2, dropout=0.2, max_seq_len=50):
        super(HistoryTransformer, self).__init__()

        self.input_proj = nn.Linear(input_size, hidden_size)

        self.pos_encoder = nn.Parameter(torch.zeros(1, max_seq_len, hidden_size))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=4,
            dim_feedforward=hidden_size * 2,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

    def forward(self, x):
        x = x.transpose(1, 2)
        seq_len = x.size(1)

        x = self.input_proj(x)
        x = x + self.pos_encoder[:, :seq_len, :]

        out = self.transformer_encoder(x)

        y_pool = out[:, -1, :]

        return y_pool

class VulnerabilityRGCN(torch.nn.Module):
    def __init__(self, in_channels, hidden_channels, num_relations, dropout,
                 max_ver_lookback=11):
        super().__init__()
        self.dropout_rate = dropout
        self.num_ver_embeddings = max_ver_lookback + 2
        self.ver_embedding = nn.Embedding(num_embeddings=self.num_ver_embeddings, embedding_dim=32)

        self.embedding_reduce = nn.Linear(in_channels + 32, hidden_channels)
        self.bn0 = nn.BatchNorm1d(hidden_channels)
        self.relu = nn.ReLU()

        self.conv1 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.bn1 = nn.BatchNorm1d(hidden_channels)

        self.conv2 = RGCNConv(hidden_channels, hidden_channels, num_relations)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.out_channels = hidden_channels

    def forward(self, x, edge_index, edge_type, batch, version) -> torch.Tensor:
        ver_idx = torch.abs(version).long().squeeze()
        ver_idx = torch.clamp(ver_idx, 0, self.num_ver_embeddings - 1)

        ver_vec = self.ver_embedding(ver_idx)

        x_combined = torch.cat([x, ver_vec], dim=1)
        x = self.embedding_reduce(x_combined)
        x = self.bn0(x)
        x = self.relu(x)

        x = self.conv1(x, edge_index, edge_type=edge_type)
        x = self.bn1(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout_rate, training=self.training)

        x = self.conv2(x, edge_index, edge_type=edge_type)
        x = self.bn2(x)
        x = F.relu(x)

        graph_embedding = global_max_pool(x, batch)
        return graph_embedding


class CrossAttentionFusionV3(nn.Module):
    def __init__(self, dim_graph, dim_hist, fusion_dim, num_heads=4, dropout=0.1, use_bidirectional=True):
        super().__init__()
        self.use_bidirectional = use_bidirectional

        self.q_proj_a = nn.Linear(dim_graph, fusion_dim)
        self.k_proj_a = nn.Linear(dim_hist, fusion_dim)
        self.v_proj_a = nn.Linear(dim_hist, fusion_dim)
        self.attn_a = nn.MultiheadAttention(fusion_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm1_a = nn.LayerNorm(fusion_dim)

        if use_bidirectional:
            self.q_proj_b = nn.Linear(dim_hist, fusion_dim)
            self.k_proj_b = nn.Linear(dim_graph, fusion_dim)
            self.v_proj_b = nn.Linear(dim_graph, fusion_dim)
            self.attn_b = nn.MultiheadAttention(fusion_dim, num_heads, dropout=dropout, batch_first=True)
            self.norm1_b = nn.LayerNorm(fusion_dim)

        self.ffn = nn.Sequential(
            nn.Linear(fusion_dim, fusion_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(fusion_dim * 2, fusion_dim),
            nn.Dropout(dropout)
        )
        self.norm2 = nn.LayerNorm(fusion_dim)

        self.classifier = nn.Sequential(
            nn.BatchNorm1d(fusion_dim),
            nn.Linear(fusion_dim, fusion_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(fusion_dim // 2, 2)
        )

    def forward(self, h_graph, h_hist):
        q_a = self.q_proj_a(h_graph).unsqueeze(1)
        k_a = self.k_proj_a(h_hist).unsqueeze(1)
        v_a = self.v_proj_a(h_hist).unsqueeze(1)

        out_a, _ = self.attn_a(query=q_a, key=k_a, value=v_a)
        fused_a = self.norm1_a(out_a + q_a)

        if self.use_bidirectional:
            q_b = self.q_proj_b(h_hist).unsqueeze(1)
            k_b = self.k_proj_b(h_graph).unsqueeze(1)
            v_b = self.v_proj_b(h_graph).unsqueeze(1)

            out_b, _ = self.attn_b(query=q_b, key=k_b, value=v_b)
            fused_b = self.norm1_b(out_b + q_b)

            h_fused = (fused_a + fused_b) / 2
        else:
            h_fused = fused_a

        h_fused = self.norm2(h_fused + self.ffn(h_fused))

        h_fused = h_fused.squeeze(1)
        logits = self.classifier(h_fused)

        return logits, h_fused

class DualTowerTransformerModel(nn.Module):
    def __init__(self, rgcn_args, transformer_args, fusion_hidden_dim=64):
        super().__init__()

        self.input_bn = nn.BatchNorm1d(transformer_args['input_size'])

        self.rgcn = VulnerabilityRGCN(**rgcn_args)
        rgcn_out_dim = rgcn_args['hidden_channels']

        self.transformer = HistoryTransformer(**transformer_args)
        transformer_out_dim = transformer_args['hidden_size']

        self.fusion = CrossAttentionFusionV3(
            dim_graph=rgcn_out_dim,
            dim_hist=transformer_out_dim,
            fusion_dim=fusion_hidden_dim,
            num_heads=4,
            use_bidirectional=True
        )

    def forward(self, data, return_embedding=False):
        graph_emb = self.rgcn(data.x, data.edge_index, data.edge_attr, data.batch, data.node_version)

        history_x = data.history_x
        if history_x.dim() == 4 and history_x.size(1) == 1:
            history_x = history_x.squeeze(1)

        normed_history_x = self.input_bn(history_x)
        hist_emb = self.transformer(normed_history_x)

        logits, fused_emb = self.fusion(graph_emb, hist_emb)

        if return_embedding:
            return logits, fused_emb
        return logits
