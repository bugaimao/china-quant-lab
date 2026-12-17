# 上期所 CTA ｜ 把换月拆成两笔交易

**[次交易日调仓清单与回报核对](STRATEGY.md)** · [策略代码](screen_orders.py) · [逐期回放](results_v2/intent_replay.csv)

读取日线、持仓和权益，生成下一交易日的逐合约平仓、开仓清单。按实际成交数量重建持仓，旧腿未平时阻断开仓。提供完全合成的换月故障样例，未接入券商下单。

[第二版研究报告](V2.md)扩展到 12 个品种、1,784 个合约和 2026 年 11 月。2019–2025 年的 339 次五日预测中，相对期限结构的平均 Rank IC 为 0.0544。第二版同时给出订单记账复核、行业剔除、跨期和前推回归，区分方向命中率与扣费收益。[下载与复现](V2.md) · [方向核验](results_v2/accuracy.csv) · [多头暴露与行业检验](results_v2/screen_checks.csv)

## 第一版 · 十品种换月账本

直接拼接未经调整的主力价格，会把换月价差混进涨跌幅。这里用同合约结算价构造趋势，分别记录旧合约平仓、新合约开仓和两边费用。信号、目标手数和实际持仓分开更新，能复盘拒单后组合究竟持有什么。

**2019–2025 年，组合在 1,699 个交易日完成 477 次双腿换月，单边成本 2 bp 下年化复合收益 4.90%，最大回撤 30.96%。** 同一风险框架下恒多组合年化 9.10%。把成交从下一交易日开盘延到再下一交易日开盘，组合年化降至 4.05%。

![十年净值与双信号组合回撤](results/equity.png)

[研究报告与回撤归因](REPORT.md) · [11 组回测](results/metrics.csv) · [月收益](results/monthly.csv) · [数据审计](results/archives.csv)

## 复现

在本目录下使用 Python 3.11 和独立虚拟环境。测试不联网，下载与回测分开执行。

~~~bash
python -m pip install -r requirements.txt
python -m unittest -v
python shfe_data.py
python run.py
~~~

[上期所数据下载](https://www.shfe.com.cn/reports/tradedata/datadownload/)提供 2015–2025 年期货年度压缩包，合计约 215 MB。脚本从官网读取目录，跳过已有下载，按表头解析跨年 Excel 文件并检查昨结算、交易单位和合约日唯一性。官方目录变动时，可从该页手动下载各年期货压缩包，保持原样存成 `.cache/2015.zip` 至 `.cache/2025.zip`，执行 `python shfe_data.py --offline`。

- 两个脚本都接受 `--cache PATH` 和 `--results PATH`。默认把原始文件和清洗面板保存在本地 `.cache/`，聚合输出在 `results/`。更换数据版本时请分开目录，并对比年度 SHA-256。
- [engine.py](engine.py) 实现逐日选约、趋势与期限结构、风险预算、撮合假设和整数手账本。[run.py](run.py) 统一生成对照、压力测试、配对区间和回撤贡献。
- [test_engine.py](test_engine.py) 使用合成数据验证换月、反手、拒单、未来扰动、延迟成交等七项行为。[第二版测试](test_v2.py)增加八项，覆盖持仓约束、筛选、标签时间和跨期成交。
- 数据使用遵循来源方条件。仓库提供代码与聚合分析结果，原始行情请从交易所获取。
