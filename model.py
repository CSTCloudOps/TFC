import torch
import torch.nn as nn
import torch.nn.functional as F



class MSA(nn.Module):
    def __init__(self, p=16, hidden_dim=64):
        super().__init__()
        self.p = p

        self.hidden_dim = hidden_dim
        
        self.base_transform = nn.Sequential(
            nn.Linear(1, 32),
            nn.GELU(),
            nn.LayerNorm(32)
        ) 
        
        self.range_factors = [2**i for i in range(3)] 

        self.num_heads = len(self.range_factors)
        
        self.head_dim = 16
        
        self.range_embeddings = nn.ModuleList([
            nn.Embedding(2*r + 1, self.head_dim) 
            for r in self.range_factors
        ])
        
        self.pos_proj = nn.ParameterList([
            nn.Parameter(torch.randn(self.head_dim)) 
            for _ in range(self.num_heads)
        ])
        
        self.query = nn.Linear(32, self.num_heads*self.head_dim)
        self.key = nn.Linear(32, self.num_heads*self.head_dim)
        self.value = nn.Linear(32, self.num_heads*self.head_dim)
        
        self.output_proj = nn.Linear(self.num_heads*self.head_dim, 128)
        
        self.output_proj2 = nn.Linear(p, 1)

        self._init_weights()

    def _init_weights(self):
        for emb in self.range_embeddings:
            nn.init.normal_(emb.weight, std=0.02)

        for param in self.pos_proj:
            nn.init.normal_(param, std=0.01)
        
        nn.init.xavier_uniform_(self.query.weight)
        
        nn.init.xavier_uniform_(self.key.weight)
        
        nn.init.xavier_uniform_(self.value.weight)

    def _create_range_mask(self, seq_len, max_range):

        r = torch.arange(seq_len, device=self.pos_proj[0].device)
        
        return (r[:, None] - r[None, :]).abs() <= max_range

    def forward(self, x):
        B = x.size(0)
        
        x = x.transpose(1, 2) 
        
        base = self.base_transform(x)  
        
        Q = self.query(base).view(B, -1, self.num_heads, self.head_dim).permute(0,2,1,3)
        K = self.key(base).view(B, -1, self.num_heads, self.head_dim).permute(0,2,1,3)
        V = self.value(base).view(B, -1, self.num_heads, self.head_dim).permute(0,2,1,3)
        
        attn_outputs = []
        
        for i in range(self.num_heads):
            max_range = self.range_factors[i] * 2

            mask = self._create_range_mask(self.p, max_range)
            
            pos = torch.arange(self.p, device=x.device)
            
            rel_pos = (pos[:, None] - pos[None, :]) + self.range_factors[i]
            
            rel_pos = torch.clamp(rel_pos, 0, 2*self.range_factors[i])
            
            pos_emb = self.range_embeddings[i](rel_pos)  # [p, p, d]

            pos_bias = torch.einsum('ijd,d->ij', pos_emb, self.pos_proj[i])  # [p, p]
            
            attn = (Q[:,i] @ K[:,i].transpose(-2,-1)) / (self.head_dim**0.5)
            
            attn = attn + pos_bias.unsqueeze(0)  # [B, p, p] + [1, p, p]
            
            attn = attn.masked_fill(~mask, -1e9)
            
            attn = F.softmax(attn, dim=-1)
            
            head_out = attn @ V[:,i]  # [B, p, d]
            
            head_out = head_out.permute(0,2,1)  # [B, d]
            
            head_out = self.output_proj2(head_out)  # [B, d]
            
            head_out = head_out.squeeze(2)
            
            attn_outputs.append(head_out)
        
        combined = torch.cat(attn_outputs, dim=1)

        return self.output_proj(combined)


class TFC_model(nn.Module):
    def __init__(self, p=16, hidden_dim=64):
        super().__init__()
        self.p = p
        
        self.fft_size = p // 2 + 1
        
        self.num_bands = 3 
        
        self.second_deriv_conv = nn.Conv1d(1, 1, kernel_size=3, padding=1, bias=False, padding_mode='reflect')
        
        self.second_deriv_conv.weight.data = torch.tensor([[[1.0, -2.0, 1.0]]], dtype=torch.float32)
        
        self.second_deriv_conv.weight.requires_grad = False
        
        self.period_detector = nn.Sequential(
            nn.Linear(p, 128),
            nn.GELU(),
            nn.LayerNorm(128),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )
        
        self.frequency_extractor = nn.ModuleDict({
            'up_project': nn.Linear(3, hidden_dim),
            'attention':  nn.MultiheadAttention(embed_dim=64, num_heads=4),
            'fusion_proj': nn.Linear(hidden_dim, 128),

        })
        
        self.cross_attention = nn.MultiheadAttention(embed_dim=128, num_heads=4)

        self.Curvature_net = MSA(p=p, hidden_dim=hidden_dim)

        self.Curvature_proj = nn.Linear(16*3, 128)

        self.base_predictor = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                d_model=p,
                nhead=4,
                dim_feedforward=256,
                dropout=0.1
            ), num_layers=2
        )
        
        self.base_proj = nn.Linear(p, 1)
        
        self.embedding_layer = nn.Linear(1, 128)
        
        self.debedding_layer = nn.Linear(128, 1)
    def forward(self, x):

        period_prob = self.period_detector(x)

        fft_vals = torch.fft.rfft(x, dim=1)
        
        batch_size, fft_size = fft_vals.shape
        
        step = fft_size // self.num_bands
        
        f_components = []
        
        for i in range(self.num_bands):
            start = i * step
        
            end = (i+1)*step if i < self.num_bands-1 else fft_size
            
            mask = torch.zeros_like(fft_vals)
        
            mask[:, start:end] = 1
            
            filtered = fft_vals * mask
        
            component = torch.fft.irfft(filtered, n=self.p, dim=1)
        
            f_components.append(component.unsqueeze(-1))  # [B, p, 1]


        x_combined = torch.cat(f_components, dim=-1)  # [B, p, num_bands]
        
        up_out= self.frequency_extractor['up_project'](x_combined)  # [B, p, 2*hidden_dim]

        attn_out, _ = self.frequency_extractor['attention'](
            up_out.permute(1, 0, 2),  # [p, B, 2h]
            up_out.permute(1, 0, 2),
            up_out.permute(1, 0, 2)
        )
        attn_out = attn_out.permute(1, 0, 2)  # [B, p, 2h]
        
        frequency_pred = self.frequency_extractor['fusion_proj'](attn_out).squeeze(-1)  # [B, p]
        
        x_deriv = self.second_deriv_conv(x.unsqueeze(1))  # [B, 1, p]
        
        Curvature_features = self.Curvature_net(x_deriv)
        
        Curvature_pred_embedded = Curvature_features  # [B, 128]
        
        frequency_pred_embedded = frequency_pred[:, -1:]
        
        base_features = self.base_predictor(x.unsqueeze(1)).squeeze(1)

        Curvature_pred_embedded = Curvature_pred_embedded.squeeze(1)  # [B, 128]
        frequency_pred_embedded = frequency_pred_embedded.squeeze(1)  # [B, 128]
        attn_out, _ = self.cross_attention(
            Curvature_pred_embedded.unsqueeze(0),  # [1, B, 1] 作为query
            frequency_pred_embedded.unsqueeze(0),  # [1, B, 1] 作为key
            frequency_pred_embedded.unsqueeze(0)   # [1, B, 1] 作为value
        )
        attn_out = attn_out.squeeze(0)  # [B, 1]
        
        periodic_pred = self.debedding_layer(attn_out)  # 融合后的周期预测
  
        base_pred = self.base_proj(base_features)

        combined_pred = (period_prob * periodic_pred + 
                        (1 - period_prob) * base_pred)
        return combined_pred