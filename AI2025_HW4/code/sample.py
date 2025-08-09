"""
Sample from a trained model
"""

import os
import sys
import pickle
from contextlib import nullcontext
import torch
import tiktoken
from model import ModelConfig, GPT


# 设置工作目录为脚本所在目录
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# -----------------------------------------------------------------------------
# 配置参数
init_from = (
    "resume"  # 从检查点恢复训练 ('resume') 或使用预训练的 GPT-2 模型 (如 'gpt2-xl')
)
out_dir = "out"  # 如果 init_from 是 'resume'，这是模型检查点的保存目录
start = "There"  # 生成文本的起始提示，可以是字符串或文件路径 (如 "FILE:prompt.txt")
num_samples = 5  # 要生成的样本数量
max_new_tokens = 50  # 每个样本生成的最大新 token 数量
temperature = 0.8  # 控制生成的随机性，1.0 表示无变化，<1.0 表示更确定，>1.0 表示更随机
top_k = 200  # 仅保留概率最高的 top_k 个 token，其余的概率设为 0
seed = 42  # 随机种子，确保生成结果可复现
device = (
    "cuda" if torch.cuda.is_available() else "cpu"
)  # 使用 GPU（如果可用），否则使用 CPU
dtype = (
    "bfloat16"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else "float16"
)  # 数据类型，可选 'float32', 'bfloat16', 'float16'
compile = False  # d是否使用 PyTorch 2.0 的编译功能以加速模型
exec(open("configurator.py").read())  # 从配置文件或命令行覆盖默认参数
# -----------------------------------------------------------------------------

# 设置随机种子以确保结果可复现
torch.manual_seed(seed)
torch.cuda.manual_seed(seed)

# 启用 TensorFloat32（tf32）以加速矩阵乘法和卷积操作
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 根据设备类型设置上下文管理器
device_type = "cuda" if "cuda" in device else "cpu"
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]
ctx = (
    nullcontext()  # 如果使用 CPU，则不启用自动混合精度
    if device_type == "cpu"
    else torch.amp.autocast(device_type=device_type, dtype=ptdtype)  # 启用自动混合精度
)

# 加载模型检查点
ckpt_path = os.path.join(out_dir, "ckpt_1.pt")  # 检查点路径
checkpoint = torch.load(ckpt_path, map_location=device)  # 加载检查点到指定设备
gptconf = ModelConfig(**checkpoint["model_args"])  # 从检查点中提取模型配置
model = GPT(gptconf)  # 初始化模型
state_dict = checkpoint["model"]  # 提取模型权重
unwanted_prefix = "_orig_mod."  # 移除权重名称中的不必要前缀
for k, v in list(state_dict.items()):
    if k.startswith(unwanted_prefix):
        state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
model.load_state_dict(state_dict)  # 加载模型权重

# 设置模型为评估模式并移动到指定设备
model.eval()
model.to(device)
if compile:
    model = torch.compile(model)  # 如果启用，使用 PyTorch 2.0 编译模型以加速

# 使用 tiktoken 加载 GPT-2 的 BPE 编码器
enc = tiktoken.get_encoding("gpt2")
encode = lambda s: enc.encode(
    s, allowed_special={"<|endoftext|>"}
)  # 编码字符串为 token
decode = lambda l: enc.decode(l)  # 解码 token 为字符串

# 编码生成提示
if start.startswith("FILE:"):  # 如果提示是文件路径，读取文件内容
    with open(start[5:], "r", encoding="utf-8") as f:
        start = f.read()
start_ids = encode(start)  # 将提示编码为 token ID
x = torch.tensor(start_ids, dtype=torch.long, device=device)[
    None, ...
]  # 转换为张量并添加批次维度

# 运行生成过程
with torch.no_grad():  # 禁用梯度计算以节省内存
    with ctx:  # 启用自动混合精度（如果适用）
        for k in range(num_samples):  # 生成指定数量的样本
            # y = model.generate(
            #     x, max_new_tokens, temperature=temperature, top_k=top_k
            # )  # 调用模型生成
            y = model.generate_with_top_p(
                x, max_new_tokens, temperature=temperature, top_p=0.9
            )
            # with open("output.txt", "w", encoding="utf-8") as f:
            #     sys.stdout = f  # 重定向标准输出到文件
            print(decode(y[0].tolist()))  # 解码生成的 token 并打印结果
            print("---------------")  # 分隔符
            # sys.stdout = sys.__stdout__
