# China Quant Lab · 中国市场量化研究

[**四页作品集 PDF**](portfolio.pdf)　·　[汇总结果核对脚本](audit.py)

[![Research checks](https://github.com/bugaimao/china-quant-lab/actions/workflows/tests.yml/badge.svg)](https://github.com/bugaimao/china-quant-lab/actions/workflows/tests.yml)

**盘口预测能提前多久？午后波动率该优化哪种误差？换月如何影响期货组合？哪些金融新闻值得复核？** 四个独立的 Python 项目从时间可用性出发，依次检验信号、风险、执行与文本判断。每个目录包含数据获取、模型、离线测试、汇总表和中文报告。

| 项目与入口 | 数据和方法 | 历史检验 | 复核材料 |
|---|---|---|---|
| [01 · 深市十档盘口](01-orderbook/) | 296.9 万行快照，PyTorch 膨胀卷积，14 项盘口特征 | 五股跨期三分类 Log Loss 0.4369，较一档树低 4.62%。跨价差后均值为负 | [报告](01-orderbook/REPORT.md) · [同架构消融](01-orderbook/results/daily.csv) |
| [04 · A 股午后波动率](04-volatility/) | 20 只股票，HAR、Gamma 回归、LightGBM、滚动折外校准 | 29,081 个股票日，方差 QLIKE 较四特征树基线低 11.23%，六年逐年更低 | [报告](04-volatility/REPORT.md) · [分年结果](04-volatility/results/year.csv) |
| [02 · 上期所 CTA](02-cta/) | 10 个品种，1,416 份合约，趋势与期限结构，整数手账本 | 2019–2025 年模拟 477 次双腿换月，单边 2 bp 时年化 4.90%，恒多年化 9.10% | [报告](02-cta/REPORT.md) · [压力测试](02-cta/results/metrics.csv) |
| [03 · 沪深金融新闻](03-news/) | 5,062 篇单标注新闻，字符特征、数字语义、模板去重 | 留出 1,087 篇，七类事件与三类情绪 Macro-F1 分别为 0.9515 和 0.7987 | [报告](03-news/REPORT.md) · [混淆矩阵](03-news/results/confusion.csv) |

## 盘口预测的时间价值

![盘口损失与延迟](01-orderbook/results/benchmark.png)

对同一批 45,416 个高分信号，按信号方向计算的下一格中间价变化为 3.23 bp，错后一格为 0.35 bp。把模型输入从十档收缩到一档，对概率预测的影响很小。去掉早期时间步，损失明显上升。[完整对照](01-orderbook/results/metrics.csv)同时给出宏平均 F1、方向 AUC 与未见股票结果。

## 从模型指标到研究判断

- **风险校准**　用过去两年折外预测分别最小化方差损失和波动率百分比误差。后者的预测方差合计只占实际的 46.08%。[午间回放](04-volatility/replay.py)在构造特征前删除未来行情。
- **换月记账**　[逐合约引擎](02-cta/engine.py)分别撮合旧仓与新仓。旧仓平仓失败就不打开替代合约，组合当日损益与逐品种贡献逐日对账。单边成本从 2 bp 增至 8 bp 时，前推年化从 4.90% 降至 2.67%。
- **新闻分流**　事件分类的简单全文基线略高于验证集选定模型。分差规则把 117 篇新闻转给人工，可覆盖 116 个情绪误判中的 47 个。[复核表](03-news/results/review.csv)保留验证阈值和未标记样本准确率。

## 如何复核

只使用 Python 标准库即可从汇总表重算关键数字。

```bash
git clone https://github.com/bugaimao/china-quant-lab.git
cd china-quant-lab
python audit.py
```

[audit.py](audit.py)检查预测分组与时间边界、信号价差、月收益复利、新闻混淆矩阵和年度误差加权。持续集成另跑四组离线单元测试。两者都不联网取行情。需要复训时，进入对应目录，按项目 README 使用 Python 3.11 独立环境。各项目可分别运行，无需安装全部依赖。

| 项目 | 数据入口 | 主要复跑命令，在各自目录中执行 |
|---|---|---|
| 01 | [Quant-Arena Public L1](https://huggingface.co/datasets/Ashitemaru/Quant-Arena-Public-L1) | `python download.py` → `python experiment.py` → `python reconcile.py` |
| 02 | [上海期货交易所](https://www.shfe.com.cn/reports/tradedata/datadownload/) | `python shfe_data.py` → `python run.py` |
| 03 | [EFSA](https://github.com/cty1934/EFSA) | `python run.py` |
| 04 | [A 股分钟数据](https://huggingface.co/datasets/neigezhu/china-a-share-1min-ohlcv) | `python fetch.py` → `python study.py` |

## 范围与许可

所有数值来自历史数据的本地实验。盘口项目评估报价变化，CTA 评估模拟成交，新闻标签反映语料标注。波动率项目借鉴 [Kaggle Optiver 评分](https://www.kaggle.com/c/optiver-realized-volatility-prediction/overview/evaluation)，采用独立 A 股样本。没有公开榜单成绩或实盘业绩。

代码以 [MIT](LICENSE) 许可发布。仓库提供聚合分析，原始市场数据、新闻正文与模型权重不随仓库分发。各数据集沿用上游条件，特别是盘口数据的 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) 非商业限制。
