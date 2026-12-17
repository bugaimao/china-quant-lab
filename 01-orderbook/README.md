# BookNet · 深市十档盘口的 15 秒价格预测

[第三版 · 两种执行延迟与同等待次数对照](V3.md)

[500 股执行策略与成交核算](STRATEGY.md) · [第二版 · 289 股扩样](V2.md) · [执行择时与成本](EXECUTION.md) · [有底仓的日内交易](overlay/REPORT.md)

扩样后的 232 只有效复核股票，三分类准确率 68.52%。跨价差后高分信号仍为负。针对已有订单选择执行时间，比固定早执行每单节约 0.286 bp。

## 第一版 · 六股可复跑实验

用过去十幅盘口快照预测下一格中间价下跌、持平和上涨的概率。项目比较一档与十档、单步与序列输入，并检验信号经受一格延迟和双边价差后的变化。

**五只股票跨期测试共 534,570 个窗口。** 三层时序卷积网络的对数损失为 **0.4369**，较一档梯度提升树的 0.4580 低 4.62%。十档树的宏平均 F1 更高。把同一批高分信号推迟 15 秒，平均有符号中间价变动从 3.23 降至 0.35 bp。跨价差诊断为负，不能把预测改善写成交易盈利。

[完整研究报告](REPORT.md) · [模型对比](results/metrics.csv) · [分股结果](results/stocks.csv) · [延迟与成本](results/costs.csv) · [区块自助法](results/daily.csv)

![左侧按模型对比三分类对数损失，右侧对比同一批信号即时和延迟一格的中间价变动](results/benchmark.png)

## 从干净环境复跑

在项目目录使用 Python 3.11 和独立虚拟环境。训练走 CPU。只运行测试无需下载行情。

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# macOS / Linux 改用 source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python download.py
python experiment.py
python reconcile.py
```

默认读取 `data/`，向 `results/` 写入聚合表与图。可向三个脚本传入相同的 `--data PATH`，向后两个传入相同的 `--out PATH`。已有结果时，运行 `python chart.py` 即可重绘主图。CPU、数值库和线程调度可能造成末位差异。

- [download.py](download.py) 固定上游版本，以 HTTP Range 读取约 132 MiB。中断后再次运行会复用分块缓存。解包至本地并按 [subset.json](subset.json) 中的发布方 SHA-256 校验。需要镜像时可指定 `--endpoint https://hf-mirror.com`，应自行确认镜像可信度。
- 若服务器不支持分块，按[上游数据卡](https://huggingface.co/datasets/Ashitemaru/Quant-Arena-Public-L1/tree/fa85d7b95e56e81317ac349f52e916ca482f0f68)下载约 6.23 GB 的 tar 文件，在本地解压，把清单里的六个 Parquet 放入 `data/`。再次运行下载脚本即可离线校验。
- [quotes.py](quotes.py) 构建时点特征和连续窗口。[experiment.py](experiment.py) 训练、选轮、评分并调用绘图程序。[reconcile.py](reconcile.py) 使用独立的 Pandas 时间窗口实现，核对有效样本数和持平标签数。
- [test_orderbook.py](test_orderbook.py) 覆盖文件损坏、时间缺口、过期报价、买卖压力、未来扰动、留出切分、价差符号和配对统计。

## 数据与引用

数据由 Ashitemaru 发布，见 [Quant-Arena Public L1](https://huggingface.co/datasets/Ashitemaru/Quant-Arena-Public-L1)，配套工作为 *Quant-Arena: Benchmarking LLM Agents for Quantitative Trading Research*（2026）。原数据按 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 提供，限非商业用途。这里按股票取子集、构造特征并报告汇总统计，不分发快照或权重。代码许可不改变第三方数据的使用条件。
