import re
import matplotlib.pyplot as plt
import matplotlib

# 设置字体为黑体，解决中文显示问题
matplotlib.rcParams["font.sans-serif"] = ["SimHei"]  # 设置字体为黑体
matplotlib.rcParams["axes.unicode_minus"] = False  # 解决负号显示问题


def parse_log_file(log_file_path):
    iterations = []
    win_rates = []
    no_lose_rates = []

    with open(log_file_path, "r") as file:
        log_data = file.read()

    # 匹配每次接受新模型或拒绝新模型的相关信息
    pattern_accept = re.compile(
        r"------ Start Self-Play Iteration (\d+) ------.*?"
        r"\[ACCEPT NEW MODEL\].*?"
        r"\[EVALUATION RESULT\]: win(\d+), lose(\d+), draw(\d+)",
        re.DOTALL,
    )
    pattern_reject = re.compile(
        r"------ Start Self-Play Iteration (\d+) ------.*?" r"\[REJECT NEW MODEL\]",
        re.DOTALL,
    )

    matches_accept = pattern_accept.findall(log_data)
    matches_reject = pattern_reject.findall(log_data)

    # 将接受新模型的结果存储
    accept_results = {int(match[0]): match for match in matches_accept}

    # 遍历所有迭代
    max_iteration = max(
        max(accept_results.keys(), default=0),
        max((int(match) for match in matches_reject), default=0),
    )

    last_win_rate = 0
    last_no_lose_rate = 0

    for iteration in range(1, max_iteration + 1):
        if iteration in accept_results:
            match = accept_results[iteration]
            win = int(match[1])
            lose = int(match[2])
            draw = int(match[3])
            total = win + lose + draw

            win_rate = (win / total) * 100  # 转换为百分数
            no_lose_rate = ((win + draw) / total) * 100  # 转换为百分数

            last_win_rate = win_rate
            last_no_lose_rate = no_lose_rate
        else:
            # 如果拒绝新模型，使用上一次的值
            win_rate = last_win_rate
            no_lose_rate = last_no_lose_rate

        iterations.append(iteration)
        win_rates.append(win_rate)
        no_lose_rates.append(no_lose_rate)

    return iterations, win_rates, no_lose_rates


def plot_results(iterations, win_rates, no_lose_rates):
    plt.figure(figsize=(10, 6))
    plt.plot(iterations, win_rates, label="胜率 (%)", marker="o")
    plt.plot(iterations, no_lose_rates, label="不输率 (%)", marker="o")
    plt.xlabel("迭代次数")
    plt.ylabel("比率 (%)")
    plt.title("模型评估胜率与不输率")
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":
    log_file_path = "d:\\code\\AI_Intro\\AI2025_HW3\\log_cnn1.txt"
    iterations, win_rates, no_lose_rates = parse_log_file(log_file_path)
    plot_results(iterations, win_rates, no_lose_rates)
