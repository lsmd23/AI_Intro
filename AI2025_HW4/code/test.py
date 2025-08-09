import math
import inspect
from dataclasses import dataclass

import torch
import torch.nn as nn
from torch.nn import functional as F


def print_tensor(x: torch.Tensor):
    """
    打印张量的形状和内容。
    Args:
        x: 输入张量
    """
    print(f"Shape: {x.shape}, Content: {x}")


# ###################
# # TODO: 实现旋转位置编码
# def RoPE_for_vector(x: torch.Tensor):
#     """
#     实现旋转位置编码（RoPE）用于向量输入，对输入张量的最后一维作编码操作。
#     Args:
#         x: 输入向量，形状为 (...L, d)
#     Returns:
#         x_rope: 应用 RoPE 后的向量，形状为 (...L, d)
#     """
#     d = x.shape[-1]  # 获取张量最后一维的维度
#     assert d % 2 == 0, "RoPE requires even dimension"
#     half_d = d // 2  # 将最后一维分成两部分
#     # x = x.reshape(
#     #     x.shape[:-1] + (d // 2, 2)
#     # )  # 将最后一维分成两部分，形状变为 (..., d/2, 2)
#     # x = x.unsqueeze(-2)  # 在倒数第二维增加一个维度，形状变为 (..., d/2, 1, 2)

#     pos = torch.arange(x.shape[-2], device=x.device)  # 获取序列长度为位置张量
#     # print_tensor(pos)  # 打印位置张量的形状和内容
#     theta_i = 1 / torch.pow(10000, 2 * torch.arange(half_d, device=x.device) / d)
#     # print_tensor(theta_i)  # 打印 theta 的形状和内容
#     # 计算 RoPE 的角度
#     theta = pos.unsqueeze(-1) * theta_i.unsqueeze(0)  # 扩展位置张量和 theta_i 的维度
#     print_tensor(theta)  # 打印 theta 的形状和内容

#     sin_theta = torch.sin(theta)
#     cos_theta = torch.cos(theta)

#     x_1, x_2 = torch.split(x, half_d, dim=-1)  # 将最后一维分成两部分
#     print_tensor(x_1)  # 打印 x_1 的形状和内容
#     print_tensor(x_2)  # 打印 x_2 的形状和内容

#     y_1 = x_1 * cos_theta - x_2 * sin_theta
#     y_2 = x_1 * sin_theta + x_2 * cos_theta  # 应用 RoPE 的旋转变换
#     print_tensor(y_1)  # 打印变换后的 y_1 的形状和内容

#     y = torch.cat((y_1, y_2), dim=-1)  # 将变换后的两部分拼接回去
#     print_tensor(y)  # 打印最终输出的形状和内容

#     return y  # 返回应用 RoPE 后的向量


# ###################

# if __name__ == "__main__":
#     # 测试 RoPE_for_vector 函数
#     B = 16  # 批次大小
#     h = 4  # 头数
#     L = 256  # 序列长度
#     d = 64  # 每个头的维度

#     x = torch.randn(B, h, L, d)  # 随机生成输入张量

#     x_rope = RoPE_for_vector(x)
#     print(f"Input shape: {x.shape}, RoPE output shape: {x_rope.shape}")


def generate_with_top_p(input, idx, max_new_tokens, temperature=1.0, top_p=0.9):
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
    print_tensor(input)  # 打印输入张量的形状
    for _ in range(max_new_tokens):
        logits = input.float()  # 获取当前索引对应的 logits
        print_tensor(logits)  # 打印调整温度后的 logits 形状
        # logits 的形状为 (B, vocab_size)
        probs = F.softmax(logits, dim=-1)  # 转换为概率分布
        sorted_probs, sorted_indices = torch.sort(probs, dim=1, descending=True)
        # 按照概率从大到小排序
        print_tensor(sorted_probs)
        print_tensor(sorted_indices)  # 打印排序后的概率和索引
        cumulative_probs = torch.cumsum(sorted_probs, dim=1)  # 计算累积概率
        mask = cumulative_probs <= top_p
        # 创建一个掩码，保留累积概率小于等于 top_p 的部分
        mask[:, 0] = True  # 确保第一个元素被保留
        print_tensor(mask)  # 打印掩码的形状和内容

        # 将掩码应用到排序后的索引上
        masked_indices = torch.where(
            mask, sorted_indices, torch.tensor(-1.0, device=sorted_indices.device)
        )
        masked_probs = torch.where(
            mask, sorted_probs, torch.tensor(0.0, device=sorted_probs.device)
        )
        print_tensor(masked_indices)  # 打印掩码后的索引
        print_tensor(masked_probs)
        normalized_masked_probs = masked_probs / masked_probs.sum(dim=1, keepdim=True)
        print_tensor(normalized_masked_probs)  # 打印归一化后的概率

        # 从掩码后的概率分布中采样
        sampled_indices = torch.multinomial(
            normalized_masked_probs, num_samples=1, replacement=True
        )
        print_tensor(sampled_indices)  # 打印采样的索引

        idx_next = torch.gather(masked_indices, dim=1, index=sampled_indices)

        print_tensor(idx_next)
        print_tensor(idx)
        idx = torch.cat((idx, idx_next), dim=1)  # 将新采样的词追加到序列中
        print_tensor(idx)

    return idx
    ##########################


if __name__ == "__main__":
    # 测试 generate_with_top_p 函数
    B = 2  # 批次大小
    T = 256  # 序列长度
    vocab_size = 16  # 词汇表大小

    input = torch.rand(B, vocab_size)  # 随机生成输入索引
    # print_tensor(input)  # 打印输入张量的形状
    idx = torch.randint(0, vocab_size, (B, 1))  # 随机生成初始索引
    # print_tensor(idx)  # 打印初始索引的形状
    max_new_tokens = 50  # 要生成的新词数
    temperature = 1.0  # 采样温度

    top_p = 0.9  # top-p (nucleus) 采样概率

    # 调用 generate_with_top_p 函数进行文本生成
    generated_idx = generate_with_top_p(input, idx, max_new_tokens, temperature, top_p)
