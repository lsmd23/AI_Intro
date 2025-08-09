import os
import time
import math
import pickle
import sys
from contextlib import nullcontext

import numpy as np
import torch

from model_RoPE import ModelConfig, GPT

# set working directory to the script's directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))


# # ------------------------------- log config -----------------------------------
# # 打开日志文件
# log_file = open("log.txt", "w")

# # 将标准输出重定向到日志文件
# sys.stdout = log_file


# ----------------------------- Configuration ----------------------------------
# 配置训练的超参数和系统参数
out_dir = "out-wikitext"  # 模型检查点保存目录
eval_interval = 250  # 每隔 250 步进行一次评估
log_interval = 10  # 每隔 10 步打印一次日志
eval_iters = 200  # 评估时的迭代次数
eval_only = False  # 是否只进行评估而不训练
always_save_checkpoint = True  # 是否总是保存检查点
init_from = "scratch"  # 模型初始化方式（从头开始训练）

# 数据相关配置
dataset = "wikitext"  # 数据集名称
gradient_accumulation_steps = 5 * 8  # 梯度累积步数，用于模拟更大的批量大小
batch_size = 12  # 每次迭代的批量大小
block_size = 1024  # 序列长度

# 模型架构配置
n_layer = 8  # Transformer 块的数量
n_head = 8  # 多头注意力的头数
n_embd = 512  # 嵌入维度
dropout = 0.2  # Dropout 概率
bias = True  # 是否在线性层中使用偏置

# 优化器配置
learning_rate = 6e-4  # 学习率
max_iters = 50  # 最大训练迭代次数
weight_decay = 1e-1  # 权重衰减系数
beta1 = 0.9  # Adam 优化器的 beta1 参数
beta2 = 0.95  # Adam 优化器的 beta2 参数
grad_clip = 1.0  # 梯度裁剪阈值

# 学习率调度
decay_lr = True  # 是否使用学习率衰减
warmup_iters = 2000  # 学习率预热的迭代次数
lr_decay_iters = 20000  # 学习率衰减的总步数
min_lr = 6e-5  # 最小学习率

# 系统配置
device = "cuda" if torch.cuda.is_available() else "cpu"  # 设备类型
# device = "cuda"  # 使用 GPU 训练
dtype = (
    "bfloat16"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else "float16"
)  # 数据类型
# compile = True  # 是否使用 PyTorch 2.0 的编译功能
compile = False  # 禁用编译功能以避免兼容性问题

# Override config from CLI/config file
config_keys = [
    k
    for k, v in globals().items()
    if not k.startswith("_") and isinstance(v, (int, float, bool, str))
]
exec(open("configurator.py").read())
config = {k: globals()[k] for k in config_keys}

# ----------------------------- Initialization ----------------------------------
seed_offset = 0

tokens_per_iter = gradient_accumulation_steps * batch_size * block_size
print(f"tokens per iteration will be: {tokens_per_iter:,}")

os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(42 + seed_offset)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

device_type = "cuda" if "cuda" in device else "cpu"
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]

# ----------------------------- Dataset Loader ----------------------------------
data_dir = os.path.join("data", dataset)  # 数据目录


def get_batch(split) -> tuple[torch.Tensor, torch.Tensor]:
    """
    从二进制文件中加载一个批次的数据。
    Args:
        split: 数据集的分割（'train' 或 'val'）
    Returns:
        x, y: 输入和目标序列的张量
    例如，x 是一个形状为 (batch_size, block_size) 的张量，y 是下一个 token 的目标。
    """
    data_path = os.path.join(data_dir, f"{split}.bin")  # 数据文件路径
    data = np.memmap(data_path, dtype=np.uint16, mode="r")  # 加载二进制数据
    ix = torch.randint(len(data) - block_size, (batch_size,))  # 随机采样序列块
    x = torch.stack(
        [torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix]
    )  # 输入序列
    y = torch.stack(
        [
            torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64))
            for i in ix
        ]
    )  # 目标序列
    if device_type == "cuda":
        # 如果使用 GPU，则将数据固定到显存中以提高性能
        return x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
            device, non_blocking=True
        )
    return x.to(device), y.to(device)  # 返回


# ----------------------------- Model Initialization ----------------------------
iter_num = 0  # 当前迭代次数
best_val_loss = 1e9  # 最佳验证损失
meta_path = os.path.join(data_dir, "meta.pkl")  # 元数据文件路径

model_args = dict(
    n_layer=n_layer,
    n_head=n_head,
    n_embd=n_embd,
    block_size=block_size,
    bias=bias,
    vocab_size=50304,  # 词汇表大小
    dropout=dropout,
)

if init_from == "scratch":
    # 从头初始化模型
    print("Initializing a new model from scratch")
    gptconf = ModelConfig(**model_args)  # 创建模型配置
    model = GPT(gptconf)  # 初始化 GPT 模型

elif init_from == "resume":
    # 从检查点恢复模型
    print(f"Resuming training from {out_dir}")
    checkpoint = torch.load(os.path.join(out_dir, "ckpt.pt"), map_location=device)
    for k in model_args:
        if k in checkpoint["model_args"]:
            model_args[k] = checkpoint["model_args"][k]  # 更新模型参数
    model = GPT(ModelConfig(**model_args))  # 初始化 GPT 模型
    state_dict = checkpoint["model"]
    for k in list(state_dict):
        if k.startswith("_orig_mod."):
            state_dict[k[len("_orig_mod.") :]] = state_dict.pop(k)  # 去掉前缀
    model.load_state_dict(state_dict)  # 加载模型权重
    iter_num = checkpoint["iter_num"]  # 恢复迭代次数
    best_val_loss = checkpoint["best_val_loss"]  # 恢复最佳验证损失

if block_size < model.config.block_size:
    # 如果 block_size 小于模型的 block_size，则裁剪模型
    model.crop_block_size(block_size)
    model_args["block_size"] = block_size

model.to(device)  # 将模型移动到指定设备
raw_model = model  # 保存原始模型

# scaler = torch.cuda.amp.GradScaler(enabled=(dtype == 'float16'))
# you could use mixed precision training if you are familar with it
optimizer = model.configure_optimizers(
    weight_decay, learning_rate, (beta1, beta2), device_type
)
if init_from == "resume":
    optimizer.load_state_dict(checkpoint["optimizer"])
checkpoint = None

if compile:
    print("compiling the model... (takes a ~minute)")
    model = torch.compile(model)


# ----------------------------- Evaluation and Training --------------------------
@torch.no_grad()
def estimate_loss():
    """
    评估模型在训练和验证集上的损失。
    Returns:
        out: 包含训练和验证损失的字典
    """
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y = get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / (lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


X, Y = get_batch("train")
t0 = time.time()
local_iter_num = 0

while iter_num <= max_iters:
    # 动态调整学习率
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if iter_num % eval_interval == 0:
        # 每隔 eval_interval 步评估一次模型
        losses = estimate_loss()
        print(
            f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
        )
        if losses["val"] < best_val_loss or always_save_checkpoint:
            # 如果验证损失改善或设置为总是保存，则保存检查点
            best_val_loss = losses["val"]
            if iter_num > 0:
                print(f"saving checkpoint to {out_dir}")
                torch.save(
                    {
                        "model": raw_model.state_dict(),
                        "optimizer": optimizer.state_dict(),
                        "model_args": model_args,
                        "iter_num": iter_num,
                        "best_val_loss": best_val_loss,
                        "config": config,
                    },
                    os.path.join(out_dir, "ckpt.pt"),
                )

    if iter_num == 0 and eval_only:
        # 如果只进行评估，则退出循环
        break

    #######################
    # TODO: 实现梯度累积逻辑
    # 累积梯度后调用 optimizer.step() 更新模型参数
    model.train()  # 切换到训练模式
    optimizer.zero_grad()  # 清零梯度
    loss = torch.zeros(1, device=device, dtype=ptdtype)  # 初始化损失

    for _ in range(gradient_accumulation_steps):
        X, Y = get_batch("train")  # 获取一个批次的数据
        _, step_loss = model(X, Y)  # 前向传播计算损失
        step_loss = step_loss / gradient_accumulation_steps
        # 将损失除以梯度累积步数，以便在多次迭代中平均损失
        loss += step_loss
        step_loss.backward()  # 累积梯度
        # loss_grad += step_loss.item()
    loss /= gradient_accumulation_steps  # 平均损失
    optimizer.step()  # 更新模型参数
    optimizer.zero_grad()  # 清零梯度以准备下一次迭代
    #######################

    t1 = time.time()
    if iter_num % log_interval == 0:
        # 打印日志
        lossf = loss.item() * gradient_accumulation_steps
        if local_iter_num >= 5:
            print(f"iter {iter_num}: loss {lossf:.4f}, time {(t1 - t0)*1000:.2f}ms")
    t0 = t1

    iter_num += 1
    local_iter_num += 1

# # ------------------------------- log config -----------------------------------
# # 恢复标准输出到控制台
# sys.stdout = sys.__stdout__

# # 关闭日志文件
# log_file.close()
