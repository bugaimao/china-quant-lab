# 午休时点的 A 股波动率预测

[第三版 · 漏报分解、概率校准与预警名额结转](V3.md)

[新增 2026 年午间风险预警检验](V2.md) · [风险排序代码](alerts.py) · [逐月结果](results/alerts.csv)

每天 11:30，输入历史午后风险和当天上午的量价路径，预测 13:05 至 15:00 的 24 段五分钟收益平方和，首段以 11:30 为起点。用同一组 HAR 和 LightGBM 预测分别优化方差风险与竞赛式百分比误差。

在 2020–2025 年的 29,081 个股票日中，Risk 组合将四特征树基线的 QLIKE 从 0.2644 降至 **0.2347**。按 RMSPE 调整的组合则显著低估了整体方差。[完整报告](REPORT.md)给出两个尺度参数的推导、年度前推结果、低波动敏感性和初版未过滤对照。

![两种目标](results/calibration.png)

## CPU 复跑

使用 Python 3.11，在本目录的独立虚拟环境中执行。下载约 270 MB 的 [A 股分钟数据](https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv)，每只股票独立校验。默认从 Hugging Face 获取。经自行确认可信后，可改用 `python fetch.py --host hf-mirror.com`。遇到限流请稍后重试，已通过校验的文件会复用。

```bash
python -m pip install -r requirements.txt
python -m unittest discover -v
python fetch.py
python study.py
python study.py --include-inactive --out results/unfiltered
python replay.py --day 2025-03-03
```

- [fetch.py](fetch.py) 固定下载版本，本次下载文件的 SHA-256 见 [sha256.txt](sha256.txt)。
- [features.py](features.py) 用上午量价与严格滞后的下午方差构造 17 个特征。
- [study.py](study.py) 执行扩展窗口训练、历史折外校准和配对日期块重采样。默认主分析要求上午成交量为正。模型输出表写在 [results](results)。
- [replay.py](replay.py) 在构造特征前去掉指定交易日 11:30 之后的记录，打印当日两组波动率估计，单位为 bp。可选 2020–2025 年交易日。本次核对 2025-03-03，20 只股票均与完整回测输出一致。
- 数据脚本支持 `--data PATH`。只需重画已有汇总图时运行 `python plot.py`。

方法借鉴 [HAR-RV](https://doi.org/10.1093/jjfinec/nbp001) 与 [Kaggle Optiver RMSPE](https://www.kaggle.com/c/optiver-realized-volatility-prediction/overview/evaluation)。本项目使用独立的 A 股任务与本地评分。
