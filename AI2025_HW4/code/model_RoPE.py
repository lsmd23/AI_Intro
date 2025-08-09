import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


################
# def print_tensor_shape(tensor: torch.Tensor):
#     """
#     打印张量的形状。
#     Args:
#         tensor: torch.Tensor，待打印的张量
#     """
#     print(
#         f"Tensor shape: {tensor.shape}, dtype: {tensor.dtype}, device: {tensor.device}"
#     )
################


###################
# TODO: 实现旋转位置编码
def RoPE_for_vector(x: torch.Tensor):
    """
    实现旋转位置编码（RoPE）用于向量输入，对输入张量的最后一维作编码操作。
    Args:
        x: 输入向量，形状为 (...L, d)
    Returns:
        x_rope: 应用 RoPE 后的向量，形状为 (...L, d)
    """
    d = x.shape[-1]  # 获取张量最后一维的维度
    assert d % 2 == 0, "RoPE requires even dimension"
    half_d = d // 2  # 将最后一维分成两部分
    # x = x.reshape(
    #     x.shape[:-1] + (d // 2, 2)
    # )  # 将最后一维分成两部分，形状变为 (..., d/2, 2)
    # x = x.unsqueeze(-2)  # 在倒数第二维增加一个维度，形状变为 (..., d/2, 1, 2)

    pos = torch.arange(x.shape[-2], device=x.device)  # 获取序列长度为位置张量
    # print_tensor(pos)  # 打印位置张量的形状和内容
    theta_i = 1 / torch.pow(10000, 2 * torch.arange(half_d, device=x.device) / d)
    # print_tensor(theta_i)  # 打印 theta 的形状和内容
    # 计算 RoPE 的角度
    theta = pos.unsqueeze(-1) * theta_i.unsqueeze(0)  # 扩展位置张量和 theta_i 的维度

    sin_theta = torch.sin(theta)
    cos_theta = torch.cos(theta)

    x_1, x_2 = torch.split(x, half_d, dim=-1)  # 将最后一维分成两部分

    y_1 = x_1 * cos_theta - x_2 * sin_theta
    y_2 = x_1 * sin_theta + x_2 * cos_theta  # 应用 RoPE 的旋转变换

    y = torch.cat((y_1, y_2), dim=-1)  # 将变换后的两部分拼接回去

    return y  # 返回应用 RoPE 后的张量


###################


@dataclass
class ModelConfig:
    block_size: int = 256
    vocab_size: int = 50304
    n_layer: int = 8
    n_head: int = 8
    n_embd: int = 512
    dropout: float = 0.0
    bias: bool = True


class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        ##########################
        # TODO: 实现自回归注意力机制
        # 可能需要使用的参数：config.n_embd, config.n_head, config.dropout, config.bias
        self.config = config
        self.W_query = nn.Parameter(
            torch.empty(config.n_embd, config.n_embd)
        )  # 查询权重矩阵
        self.W_key = nn.Parameter(torch.empty(config.n_embd, config.n_embd))
        # 键权重矩阵
        self.W_value = nn.Parameter(torch.empty(config.n_embd, config.n_embd))
        # 值权重矩阵
        self.bias_query = nn.Parameter(torch.empty(config.n_embd))  # 查询偏置
        self.bias_key = nn.Parameter(torch.empty(config.n_embd))
        # 键偏置
        self.bias_value = nn.Parameter(torch.empty(config.n_embd))
        # 值偏置

        self.W_concat = nn.Parameter(torch.empty(config.n_embd, config.n_embd))
        # 合并权重矩阵（用于输出）
        self.bias_concat = nn.Parameter(torch.empty(config.n_embd))
        # 合并偏置（用于输出）
        ##########################

    def forward(self, x):
        # pass
        # 输入 x 的形状: (B, L, C)
        # 输出的形状: (B, L, C)
        ##########################
        # TODO: 实现自回归注意力机制

        # 1. 带偏置的QKV映射
        Query = torch.matmul(x, self.W_query) + self.bias_query  # 查询
        Key = torch.matmul(x, self.W_key) + self.bias_key  # 键
        Value = torch.matmul(x, self.W_value) + self.bias_value  # 值

        # 2. 重构为多头形式
        Query = Query.reshape(
            Query.shape[0],
            Query.shape[1],
            self.config.n_head,
            Query.shape[2] // self.config.n_head,
        ).permute(
            0, 2, 1, 3
        )  # (B, n_head, L, C/n_head)
        Key = Key.reshape(
            Key.shape[0],
            Key.shape[1],
            self.config.n_head,
            Key.shape[2] // self.config.n_head,
        ).permute(
            0, 2, 1, 3
        )  # (B, n_head, L, C/n_head)
        Value = Value.reshape(
            Value.shape[0],
            Value.shape[1],
            self.config.n_head,
            Value.shape[2] // self.config.n_head,
        ).permute(
            0, 2, 1, 3
        )  # (B, n_head, L, C/n_head)
        # print_tensor_shape(Query)  # 打印查询的形状

        # 2.* 将 Query 和 Key 应用 RoPE
        Query = RoPE_for_vector(Query)
        Key = RoPE_for_vector(Key)

        # print_tensor_shape(Query)  # 打印应用 RoPE 后的查询形状

        # 3. 缩放点积注意力
        Key = Key.permute(0, 1, 3, 2)  # (B, n_head, C/n_head, L)
        d = Query.shape[-1]  # 每个头的维度
        Attention_score = torch.matmul(Query, Key) / math.sqrt(d)  # (B, n_head, L, L)

        # 4. 应用掩码
        mask = torch.tril(
            torch.ones(
                Attention_score.shape[-1], Attention_score.shape[-1], device=x.device
            ),
            diagonal=1,
        )  # (L, L)的下三角矩阵（上三角为0）
        Attention_score = Attention_score.masked_fill(mask == 0, float("-inf"))
        # 将上三角部分的注意力得分设置为负无穷大，确保自回归特性
        # print_tensor_shape(Attention_score)  # 打印掩码后的注意力得分形状

        # 5. 归一化注意力得分
        Attention_score = F.softmax(Attention_score, dim=-1)
        # (B, n_head, L, L)，在最后一个维度上进行 softmax 归一化
        # print_tensor_shape(Attention_score)  # 打印归一化后的注意力得分形状

        # 6. 计算注意力输出
        Z_matrix = torch.matmul(Attention_score, Value)
        # (B, n_head, L, C/n_head)
        # print_tensor_shape(Z_matrix)  # 打印注意力输出的形状

        # 7. 头合并与线性变换
        Z_matrix = Z_matrix.permute(0, 2, 1, 3)
        Z_matrix = Z_matrix.reshape(
            Z_matrix.shape[0], Z_matrix.shape[1], -1
        )  # (B, L, C)
        # print_tensor_shape(Z_matrix)  # 打印头合并后的形状
        Y_matrix = torch.matmul(Z_matrix, self.W_concat) + self.bias_concat
        # print_tensor_shape(Y_matrix)  # 打印最终输出的形状
        # 最终输出形状为 (B, L, C)，通过线性变换和偏置
        return Y_matrix  # 返回注意力输出
        ##########################


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.ln_1 = nn.LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = nn.LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),
                drop=nn.Dropout(config.dropout),
                h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),
                ln_f=nn.LayerNorm(config.n_embd),
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.transformer.wte.weight = (
            self.lm_head.weight
        )  # https://paperswithcode.com/method/weight-tying

        # init all weights
        self.apply(self._init_weights)
        # apply special scaled init to the residual projections, per GPT-2 paper
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

        # report number of parameters
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=True):
        """
        Return the number of parameters in the model.
        For non-embedding count (default), the position embeddings get subtracted.
        The token embeddings would too, except due to the parameter sharing these
        params are actually used as weights in the final layer, so we include them.
        """
        n_params = sum(p.numel() for p in self.parameters())
        return n_params

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        device = idx.device
        b, t = idx.size()
        assert (
            t <= self.config.block_size
        ), f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device)  # shape (t)

        # forward the GPT model itself
        tok_emb = self.transformer.wte(idx)  # token embeddings of shape (b, t, n_embd)
        x = self.transformer.drop(tok_emb)
        for block in self.transformer.h:
            x = block(x)
        x = self.transformer.ln_f(x)

        if targets is not None:
            # if we are given some desired targets also calculate the loss
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # inference-time mini-optimization: only forward the lm_head on the very last position
            logits = self.lm_head(
                x[:, [-1], :]
            )  # note: using list [-1] to preserve the time dim
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        # model surgery to decrease the block size if necessary
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        for block in self.transformer.h:
            if hasattr(block.attn, "bias"):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        param_dict = {pn: p for pn, p in self.named_parameters()}
        param_dict = {pn: p for pn, p in param_dict.items() if p.requires_grad}
        decay_params = [p for n, p in param_dict.items() if p.dim() >= 2]
        nodecay_params = [p for n, p in param_dict.items() if p.dim() < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": nodecay_params, "weight_decay": 0.0},
        ]
        num_decay_params = sum(p.numel() for p in decay_params)
        num_nodecay_params = sum(p.numel() for p in nodecay_params)
        print(
            f"num decayed parameter tensors: {len(decay_params)}, with {num_decay_params:,} parameters"
        )
        print(
            f"num non-decayed parameter tensors: {len(nodecay_params)}, with {num_nodecay_params:,} parameters"
        )
        # Create AdamW optimizer and use the fused version if it is available
        fused_available = "fused" in inspect.signature(torch.optim.AdamW).parameters
        use_fused = fused_available and device_type == "cuda"
        extra_args = dict(fused=True) if use_fused else dict()
        optimizer = torch.optim.AdamW(
            optim_groups, lr=learning_rate, betas=betas, **extra_args
        )
        print(f"using fused AdamW: {use_fused}")

        return optimizer

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        """
        idx: Tensor of shape (B, T)
        max_new_tokens: number of tokens to generate
        temperature: sampling temperature
        top_k: top-k filtering (int)
        """
        for _ in range(max_new_tokens):
            # if the sequence context is growing too long we must crop it at block_size
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )
            # forward the model to get the logits for the index in the sequence
            logits, _ = self(idx_cond)
            # pluck the logits at the final step and scale by desired temperature
            logits = logits[:, -1, :] / temperature
            # optionally crop the logits to only the top k options
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            # apply softmax to convert logits to (normalized) probabilities
            probs = F.softmax(logits, dim=-1)
            # sample from the distribution
            idx_next = torch.multinomial(probs, num_samples=1)
            # append sampled index to the running sequence and continue
            idx = torch.cat((idx, idx_next), dim=1)

        return idx
