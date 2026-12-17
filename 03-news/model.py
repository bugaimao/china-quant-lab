"""CPU text classifiers. No company metadata, reference event, or tone enters features."""

import re
from collections import Counter

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.svm import LinearSVC

from corpus import clean, mask

TASKS = ("event", "tone")
VARIANTS = ("majority", "plain", "title", "dual", "semantic")

# Surface forms share a channel so that uncommon rephrasings inherit training evidence.
# No hand-assigned sentiment or event label is appended to a row.
CUES = {
    "earnings": r"净利|盈利|亏损|归母|扣非|业绩|扭亏|预亏",
    "guidance": r"预告|预计|预增|预减|预盈|预亏|有望",
    "positive_change": r"增长|预增|增加|上升|上涨|提升|上调|同比增|同比升|大涨|涨停|扭亏|转盈|减亏|上修",
    "negative_change": r"下降|预减|减少|下滑|下跌|跌停|降低|下调|同比减|同比降|大跌|转亏|预亏|亏损扩大|下修",
    "sales": r"销售量|销量|销售额|市占率|产量",
    "buy": r"增持|增购|买入",
    "sell": r"减持|卖出|抛售",
    "block_sale": r"不.{0,3}减持|未减持|取消减持|终止减持|减持.{0,4}终止",
    "pledge": r"质押|质权",
    "release": r"解除质押|解押|解质|解除部分质押",
    "unlock": r"解禁|限售股|上市流通",
    "bid": r"中标|预中标|订单|签约|签订|合同",
    "buyback": r"回购|注销股份",
    "grant": r"补助|补贴|奖励资金",
    "patent": r"专利|认证|知识产权|批准|获批|注册证|许可|资质",
    "enforce": r"处罚|问询|监管|立案|违规|警示函|调查|诉讼|仲裁|违法|罚款",
    "exit": r"辞职|离职|辞去|辞任|解聘|辞呈|卸任|辞退",
    "staff": r"董事|监事|总经理|总裁|高管|董秘|裁员|聘任",
    "rating": r"评级|维持.{0,6}买入|目标价|研究报告",
    "invest": r"出资|投资|设立|收购|增资|募资|融资|重组|定增|增发|发行",
    "incentive": r"激励|员工持股|股票期权|授予",
    "visit": r"调研|接待|机构走访",
    "flow": r"净流入|净买入|净卖出|净流出|资金流|两融",
    "uncertain": r"或将|拟|计划|可能|尚未",
    "negate": r"并未|不再|否认|澄清|不存在|终止|取消",
}
RULES = {k: re.compile(v) for k, v in CUES.items()}


def flags(text):
    s = clean(text)
    found = {k for k, v in RULES.items() if v.search(s)}
    for m in re.finditer(r"([+-]?)\s*(\d+(?:\.\d+)?)\s*%", s):
        sign = "minus" if m[1] == "-" else "plus" if m[1] == "+" else "unsigned"
        amount = float(m[2])
        size = "small" if amount < 5 else "medium" if amount < 30 else "large"
        found.update([f"pct/{sign}", f"pct/{size}"])
    # Require proximity. A lower loss and a lower profit need different features.
    for subject in ["净利", "亏损", "销量", "收入", "营收", "股价", "评级"]:
        for m in re.finditer(subject, s):
            context = s[m.end() : m.end() + 15]
            for direction in ["positive_change", "negative_change"]:
                if RULES[direction].search(context):
                    found.add(subject + "/" + direction)
    return found


def cues(title, body):
    h, b = flags(title), flags(body)
    return {key: float(2 * (key in h) + (key in b)) for key in sorted(h | b)}


def tfidf():
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(1, 3),
        min_df=2,
        sublinear_tf=True,
        lowercase=False,
    )


class Classifier:
    def __init__(self, kind):
        if kind not in VARIANTS:
            raise ValueError(kind)
        self.kind = kind
        self.title = tfidf()
        self.doc = tfidf()
        self.rule = DictVectorizer()
        self.models = {}

    def features(self, pairs, fit=False):
        def apply(encoder, values):
            return encoder.fit_transform(values) if fit else encoder.transform(values)

        if self.kind == "plain":
            return apply(self.doc, [clean(h + "。" + b) for h, b in pairs])
        title = apply(self.title, [mask(h) for h, b in pairs])
        if self.kind == "title":
            return title
        body = apply(self.doc, [mask(b) for h, b in pairs])
        channels = [title, body]
        if self.kind == "semantic":
            tags = apply(self.rule, [cues(h, b) for h, b in pairs])
            channels.append(0.8 * normalize(tags))
        return normalize(hstack(channels, format="csr"))

    def fit(self, rows):
        if self.kind != "majority":
            X = self.features([(x.title, x.body) for x in rows], fit=True)
        for task in TASKS:
            y = [getattr(x, task) for x in rows]
            if self.kind == "majority":
                self.models[task] = Counter(y).most_common(1)[0][0]
            else:
                self.models[task] = LinearSVC(
                    C=2,
                    class_weight="balanced",
                    random_state=42,
                    max_iter=5000,
                    dual=True,
                ).fit(X, y)
        return self

    def predict(self, pairs):
        if self.kind == "majority":
            return {t: np.repeat(m, len(pairs)) for t, m in self.models.items()}
        X = self.features(pairs)
        preds = {t: m.predict(X) for t, m in self.models.items()}
        scores = self.models["tone"].decision_function(X)
        if scores.ndim == 1:
            preds["gap"] = 2 * np.abs(scores)
        else:
            ranked = np.sort(scores, axis=1)
            preds["gap"] = ranked[:, -1] - ranked[:, -2]
        return preds
