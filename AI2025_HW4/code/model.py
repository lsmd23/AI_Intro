import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


################
def print_tensor_shape(tensor: torch.Tensor):
    """
    打印张量的形状。
    Args:
        tensor: torch.Tensor，待打印的张量
    """
    print(
        f"Tensor shape: {tensor.shape}, dtype: {tensor.dtype}, device: {tensor.device}"
    )


################


# 定义模型的配置类，包含模型的超参数
@dataclass
class ModelConfig:
    block_size: int = 256  # 输入序列的最大长度
    vocab_size: int = 50304  # 词汇表大小
    n_layer: int = 8  # Transformer 块的数量
    n_head: int = 8  # 多头注意力的头数
    n_embd: int = 512  # 嵌入维度 = 8 * 64(每个头的维度)
    dropout: float = 0.0  # Dropout 概率
    bias: bool = True  # 是否在线性层中使用偏置


# 自回归注意力机制类
class CausalSelfAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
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

    def forward(self, x):
        # pass
        # 输入 x 的形状: (B, L, C)
        # 输出的形状: (B, L, C)
        ##########################
        # TODO: 实现自回归注意力机制

        # print_tensor_shape(x)  # 打印输入张量的形状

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


# 前馈神经网络类
class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        # 定义前馈网络的线性层和激活函数
        self.c_fc = nn.Linear(
            config.n_embd, 4 * config.n_embd, bias=config.bias
        )  # 扩展嵌入维度
        self.gelu = nn.GELU()  # 使用 GELU 激活函数
        self.c_proj = nn.Linear(
            4 * config.n_embd, config.n_embd, bias=config.bias
        )  # 恢复嵌入维度
        self.dropout = nn.Dropout(config.dropout)  # Dropout 防止过拟合

    def forward(self, x):
        # 前向传播：线性变换 -> 激活函数 -> 线性变换 -> Dropout
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


# Transformer 块类
class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        # 定义层归一化、自注意力机制和前馈网络
        self.ln_1 = nn.LayerNorm(config.n_embd)  # 第一层归一化
        self.attn = CausalSelfAttention(config)  # 自注意力机制
        self.ln_2 = nn.LayerNorm(config.n_embd)  # 第二层归一化
        self.mlp = MLP(config)  # 前馈网络

    def forward(self, x):
        # 前向传播：残差连接 + 自注意力机制 + 前馈网络
        x = x + self.attn(self.ln_1(x))  # 自注意力机制
        x = x + self.mlp(self.ln_2(x))  # 前馈网络
        return x


# GPT 模型类
class GPT(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        # 确保配置中包含必要的参数
        assert config.vocab_size is not None
        assert config.block_size is not None
        self.config = config

        # 定义 Transformer 模块，包括嵌入层、多个 Transformer 块和输出层
        self.transformer = nn.ModuleDict(
            dict(
                wte=nn.Embedding(config.vocab_size, config.n_embd),  # 词嵌入
                wpe=nn.Embedding(config.block_size, config.n_embd),  # 位置嵌入
                drop=nn.Dropout(config.dropout),  # Dropout
                h=nn.ModuleList(
                    [Block(config) for _ in range(config.n_layer)]
                ),  # 多个 Transformer 块
                ln_f=nn.LayerNorm(config.n_embd),  # 最后一层归一化
            )
        )
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)  # 输出层
        self.transformer.wte.weight = (
            self.lm_head.weight
        )  # 权重共享（词嵌入和输出层共享权重）

        # 初始化所有权重
        self.apply(self._init_weights)
        # 对残差投影层应用特殊的初始化（根据 GPT-2 论文）
        for pn, p in self.named_parameters():
            if pn.endswith("c_proj.weight"):
                torch.nn.init.normal_(
                    p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer)
                )

        # 打印模型参数数量
        print("number of parameters: %.2fM" % (self.get_num_params() / 1e6,))

    def get_num_params(self, non_embedding=True):
        """
        返回模型的参数数量。
        如果 non_embedding=True，则不包括位置嵌入的参数。
        """
        n_params = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()  # 减去位置嵌入的参数
        return n_params

    def _init_weights(self, module):
        """
        初始化模型权重。
        """
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, idx: torch.Tensor, targets=None):
        """
        前向传播。
        Args:
            idx: torch.Tensor，输入的词索引，形状为 (batch_size, seq_len)
            targets: torch.Tensor，目标词索引，用于计算损失
        Returns:
            logits: 模型的输出
            loss: 交叉熵损失（如果提供了 targets）
        """
        device = idx.device
        b, t = idx.size()
        assert (
            t <= self.config.block_size
        ), f"Cannot forward sequence of length {t}, block size is only {self.config.block_size}"
        pos = torch.arange(0, t, dtype=torch.long, device=device)  # 位置索引

        # print_tensor_shape(pos)  # 打印位置索引的形状
        # print(pos)

        # 计算词嵌入和位置嵌入
        tok_emb = self.transformer.wte(idx)  # 词嵌入
        pos_emb = self.transformer.wpe(pos)  # 位置嵌入
        x = self.transformer.drop(tok_emb + pos_emb)  # 加和后应用 Dropout
        for block in self.transformer.h:
            x = block(x)  # 通过每个 Transformer 块
        x = self.transformer.ln_f(x)  # 最后一层归一化

        if targets is not None:
            # 如果提供了目标序列，计算交叉熵损失
            logits = self.lm_head(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1
            )
        else:
            # 推理时，仅计算最后一个位置的输出
            logits = self.lm_head(x[:, [-1], :])  # 使用列表 [-1] 保留时间维度
            loss = None

        return logits, loss

    def crop_block_size(self, block_size):
        """
        裁剪模型的 block_size（序列长度）。
        """
        assert block_size <= self.config.block_size
        self.config.block_size = block_size
        self.transformer.wpe.weight = nn.Parameter(
            self.transformer.wpe.weight[:block_size]
        )
        for block in self.transformer.h:
            if hasattr(block.attn, "bias"):
                block.attn.bias = block.attn.bias[:, :, :block_size, :block_size]

    def configure_optimizers(self, weight_decay, learning_rate, betas, device_type):
        """
        配置优化器。
        """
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
        # 创建 AdamW 优化器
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
        文本生成函数。
        Args:
            idx: 输入的词索引，形状为 (B, T)
            max_new_tokens: 要生成的最大新词数
            temperature: 采样温度
            top_k: top-k 过滤
        """
        for _ in range(max_new_tokens):
            # 如果上下文序列过长，则裁剪到 block_size
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )

            # 前向传播获取 logits
            logits, _ = self(idx_cond)

            logits = (
                logits[:, -1, :] / temperature
            )  # 取最后一个时间步的 logits 并调整温度

            if top_k is not None:
                # 仅保留 top-k 的 logits
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("Inf")
            probs = F.softmax(logits, dim=-1)  # 转换为概率分布
            idx_next = torch.multinomial(probs, num_samples=1)  # 从分布中采样
            idx = torch.cat((idx, idx_next), dim=1)  # 将新采样的词追加到序列中

        return idx

    @torch.no_grad()
    def generate_with_top_p(self, idx, max_new_tokens, temperature=1.0, top_p=0.9):
        """
        文本生成函数，使用 top-p (nucleus) 采样。

        Args:
            idx: 输入的词索引，形状为 (B, T)
            max_new_tokens: 要生成的最大新词数
            temperature: 采样温度
            top_k: top-k 过滤 (int, 可选)
            top_p: top-p (nucleus) 采样 (float, in [0, 1])
        """
        ##########################
        # TODO: Implement text generation with top-p (nucleus) sampling.
        # top_p: top-p (nucleus) sampling (float, in [0, 1])
        for _ in range(max_new_tokens):
            # 如果上下文序列过长，则裁剪到 block_size
            idx_cond = (
                idx
                if idx.size(1) <= self.config.block_size
                else idx[:, -self.config.block_size :]
            )

            # 前向传播获取 logits
            logits, _ = self(idx_cond)

            logits = (
                logits[:, -1, :] / temperature
            )  # 取最后一个时间步的 logits 并调整温度

            # logits 的形状为 (B, vocab_size)
            probs = F.softmax(logits, dim=-1)  # 转换为概率分布
            sorted_probs, sorted_indices = torch.sort(probs, dim=1, descending=True)
            # 按照概率从大到小排序

            cumulative_probs = torch.cumsum(sorted_probs, dim=1)  # 计算累积概率
            mask = cumulative_probs <= top_p
            # 创建一个掩码，保留累积概率小于等于 top_p 的部分
            mask[:, 0] = True  # 确保第一个元素被保留

            # 将掩码应用到排序后的索引上
            masked_indices = torch.where(
                mask, sorted_indices, torch.tensor(-1.0, device=sorted_indices.device)
            )
            masked_probs = torch.where(
                mask, sorted_probs, torch.tensor(0.0, device=sorted_probs.device)
            )

            normalized_masked_probs = masked_probs / masked_probs.sum(
                dim=1, keepdim=True
            )

            # 从掩码后的概率分布中采样
            sampled_indices = torch.multinomial(
                normalized_masked_probs, num_samples=1, replacement=True
            )

            idx_next = torch.gather(masked_indices, dim=1, index=sampled_indices).int()

            idx = torch.cat((idx, idx_next), dim=1)  # 将新采样的词追加到序列中

        return idx
        ##########################
