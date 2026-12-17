# China Quant Lab · 中国市场量化策略

[第三版专题研报 · 11 页](research.pdf) · [第二版研究摘要](portfolio.pdf) · [深市执行策略](01-orderbook/STRATEGY.md) · [上期所调仓策略](02-cta/STRATEGY.md) · [离线交互图表](docs/index.html) · [复核程序](audit.py)

## 第三版研究结论

| 应用 | 新证据 | 程序 |
|---|---|---|
| [01　深市执行](01-orderbook/V3.md) | 每次成功等待多付 1 bp 后，原规则正常节省 0.0810 bp，额外延迟 15 秒时为 −0.0134 bp。两时钟等权下，预测均值规则每单节省 0.0403 bp。 | [两套成本模型](01-orderbook/dual_clock.py) · [等待决策](01-orderbook/execution_policy.py) |
| [02　商品期货](02-cta/V3.md) | 原组合有 83.30% 的日收益差之和来自 2020、2025 年。组内倾斜把跟踪误差从 2.76% 降至 1.87%，年化收益从 12.62% 降至 12.13%。 | [组内权重](02-cta/soft_model.py) · [计划与回报](02-cta/STRATEGY.md) |
| [03　新闻复核](03-news/V3.md) | 7 个有稿季度，同等工时下日内低分差抓到 87 个误判，允许延后两天共抓到 94 个，当日少发现 6 个。 | [前推和复核队列](03-news/rolling.py) |
| [04　午间预警](04-volatility/V3.md) | 1,594 个交易日中，年内结转少用 69 个名额，多命中 67 次。团队需能在高压日处理最多 8 只股票。 | [名额分配](04-volatility/budget.py) · [概率校准](04-volatility/recalibrate.py) |

本轮使用已经看过的历史数据，保留未改善的规格和成本压力。下载仓库后可运行 `python audit.py` 核对关键数字。执行与期货新规则均须显式选择，旧版默认行为不变。下文和交互图表记录第二版，样本、阈值及费用口径见各自报告。

## 01　把盘口信息用于已经决定买卖的订单

**深市 500 股委托在第 15 秒或第 60 秒开始执行。** 预测等待可节省超过 1 bp 才等待。该规则在 232 只留出股票、2,415,628 笔历史模拟订单中推迟执行 10.56%，相对固定早执行平均每单节约 **0.1865 bp**。每次成功等待再扣 1 bp 后，平均节约 **0.0810 bp**。报价回放无法覆盖真实排队、冲击与订单选择偏差。

[择时程序](01-orderbook/execution_policy.py)接收两幅连续的十档盘口和一笔已通过风控的委托，输出最早执行时间和失效时间。[成交核算](01-orderbook/fill_audit.py)按父单归集实际成交数量和费用，检查部分成交、超量与超时。[逐笔回放](01-orderbook/execution_results/online_check.csv)从原始盘口重算 11,136 笔，全部与批量模型一致。[成本与随机对照](01-orderbook/EXECUTION.md)

![等待成本的临界点](01-orderbook/execution_results/cost.png)

**为什么保留执行择时，放弃追涨杀跌？** [289 只股票的盘口研究](01-orderbook/V2.md)核验 1.32 亿条 15 秒快照。BookNet 在跨股票复核组的三分类准确率为 68.52%，恒猜持平为 62.20%。高分信号扣双边价差后为 −5.83 bp。[昨日底仓卖出回补](01-orderbook/overlay/REPORT.md)的 535 次尝试平均净增量为 −17.96 bp。

## 02　上期所多头策略如何从信号走到真实合约

**每五个交易日剔除相对期限结构得分最低的三个品种。** 从 12 个品种、1,784 个合约构造信号，逐约定仓、换月、计费。用同等资金、保证金、流动性和拒单规则重放两个组合。

| 历史区间与指标 | 筛选多头 | 同风控恒多 |
|---|---:|---:|
| 2019–2025 年化复合收益 | 12.62% | 10.29% |
| 同期夏普 | 1.181 | 0.960 |
| 同期最大回撤 | −19.04% | −20.75% |
| 2026 年 1–11 月累计收益 | −1.39% | −2.85% |

![按相同风控约束复算的净值曲线](02-cta/results_v2/guarded.png)

[调仓与回报核对](02-cta/STRATEGY.md)读取截至结算日的 121 日行情、可用资金、持仓和合约约束，形成次交易日意向。只有全部减仓确认完成后才允许开仓。530 次调仓的截断输入重算与全历史回放一致。2019–2025 年日均领先恒多 0.848 bp，20 日配对分块的 95% 区间为 [−0.126, 1.849] bp。规则来自事后探索，尚无稳定超额的证据。[逐日账本](02-cta/results_v2/guarded_daily.csv) · [配对复算](02-cta/guarded_pair.py) · [原多空策略与行业剔除](02-cta/V2.md)

## 03　中文金融新闻复核

[新闻分类](03-news/REPORT.md)与[每日队列](03-news/V2.md)分开衡量模型和人力投入。2023 年 1,087 篇测试新闻中，若每天最多复核两篇，分差门槛筛出 51 篇，覆盖 116 个情绪错误中的 22 个。同日随机送审同样数量的期望为 5.82 个。[队列实现](03-news/triage.py)

## 04　午间风险估计和预警

[波动率模型](04-volatility/REPORT.md)在[2026 年新增 139 个交易日](04-volatility/V2.md)的方差损失比上午特征树低 5.59%，差值区间跨零。每天只预警四只股票时命中 204 次，简单上午方差规则为 205 次。组合适合继续验证风险总量校准，预警排序没有改善。[预警实现](04-volatility/alerts.py)

## 复核和使用

~~~bash
git clone https://github.com/bugaimao/china-quant-lab.git
cd china-quant-lab
python audit.py
python 01-orderbook/audit_execution.py
~~~

以上仅需 Python 3.11 标准库。下载仓库后可直接打开 docs/index.html 切换基准、等待滑点和预警预算。复跑各项目请分别安装对应目录下的 requirements.txt。

| 项目 | 数据及复现 | 直接入口 |
|---|---|---|
| 深市十档 | [Quant-Arena](https://huggingface.co/datasets/Ashitemaru/Quant-Arena-Public-L1) · [数据核验](01-orderbook/README.md) | [模型训练、决策与成交核算](01-orderbook/STRATEGY.md) |
| 商品期货 | [上期所](https://www.shfe.com.cn/reports/tradedata/datadownload/) · [数据整理](02-cta/README.md) | [离线换月示例](02-cta/STRATEGY.md) |
| 金融文本 | [EFSA](https://github.com/cty1934/EFSA) · [训练](03-news/README.md) | python triage.py |
| 午后方差 | [A 股分钟数据](https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv) · [训练](04-volatility/README.md) | python alerts.py |

代码按 [MIT](LICENSE) 发布。各数据源沿用上游许可，盘口数据受 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 非商业限制。原始行情、新闻全文、真实账户信息和模型权重均不随仓库分发。研究结果来自历史模拟与合成用例，未接入经纪商。
