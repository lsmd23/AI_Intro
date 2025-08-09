import re
import matplotlib.pyplot as plt

# 日志文件路径列表
log_file_paths = [
    "d:\\code\\AI_Intro\\AI2025_HW4\\code\\out-wikitext\\log_1.txt",
    "d:\\code\\AI_Intro\\AI2025_HW4\\code\\out-wikitext\\log_2.txt",
    "d:\\code\\AI_Intro\\AI2025_HW4\\code\\out-wikitext\\log_3.txt",
]

# 正则表达式匹配 "step <iter>: train loss <train_loss>, val loss <val_loss>"
pattern = r"step (\d+): train loss ([\d\.]+), val loss ([\d\.]+)"

# 用于存储每个日志文件的数据
all_iterations = []
all_train_losses = []
all_val_losses = []

# 读取每个日志文件并提取数据
for log_file_path in log_file_paths:
    iterations = []
    train_losses = []
    val_losses = []
    with open(log_file_path, "r") as file:
        for line in file:
            match = re.search(pattern, line)
            if match:
                iterations.append(int(match.group(1)))  # 提取迭代次数
                train_losses.append(float(match.group(2)))  # 提取训练损失
                val_losses.append(float(match.group(3)))  # 提取验证损失
    all_iterations.append(iterations)
    all_train_losses.append(train_losses)
    all_val_losses.append(val_losses)

# 绘制损失曲线
plt.figure(figsize=(12, 8))
for i, (iterations, train_losses, val_losses) in enumerate(
    zip(all_iterations, all_train_losses, all_val_losses)
):
    plt.plot(iterations, train_losses, label=f"Train Loss (Log {i+1})", marker="o")
    plt.plot(iterations, val_losses, label=f"Validation Loss (Log {i+1})", marker="x")

# 添加标题和标签
plt.title("Train Loss vs Validation Loss", fontsize=16)
plt.xlabel("Iterations", fontsize=14)
plt.ylabel("Loss", fontsize=14)
plt.legend(fontsize=12)
plt.grid(True)


plt.savefig("loss_comparison.png")  # 保存图形为 PNG 文件
# 显示图形
plt.show()
