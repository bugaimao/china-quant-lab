"use strict";
const get = (id) => document.getElementById(id),
  repo = "https://github.com/bugaimao/china-quant-lab/blob/main/";
const tabs = {
  execution: [
    "执行择时",
    "01-orderbook/EXECUTION.md",
    "M3 6h11m3 0h4M3 12h6m4 0h8M3 18h3m4 0h11M16 3 8 21",
  ],
  book: [
    "盘口预测",
    "01-orderbook/V2.md",
    "M3 20V5M3 20h18M7 16v-5m5 5V4m5 12V8",
  ],
  overlay: [
    "底仓交易",
    "01-orderbook/overlay/REPORT.md",
    "M3 7h17l-4-4M21 17H4l4 4",
  ],
  cta: ["商品期货", "02-cta/STRATEGY.md", "M2 17l6-9 5 5 8-10M3 21h18"],
  news: ["新闻分流", "03-news/V2.md", "M5 3h15v17H5zM8 7h9M8 11h9M8 15h5"],
  risk: ["波动率", "04-volatility/V2.md", "M2 12h4l3-9 5 18 3-9h5"],
};
const groups = [
  ["深市微观结构", ["execution", "book", "overlay"]],
  ["组合研究", ["cta", "risk"]],
  ["金融文本", ["news"]],
];
get("nav").innerHTML = groups
  .map(
    ([h, ids]) =>
      "<small>" +
      h +
      "</small>" +
      ids
        .map(
          (k) =>
            '<a href="#' +
            k +
            '"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="' +
            tabs[k][2] +
            '"/></svg>' +
            tabs[k][0] +
            "</a>",
        )
        .join(""),
  )
  .join("");
function closeNav() {
  get("rail").classList.remove("open");
  get("menu").setAttribute("aria-expanded", "false");
}
get("menu").onclick = () =>
  get("menu").setAttribute(
    "aria-expanded",
    String(get("rail").classList.toggle("open")),
  );
get("nav").onclick = closeNav;
document.addEventListener("keydown", (e) => {
  if (e.key === "Escape") closeNav();
});
let page,
  state = {},
  rows,
  columns,
  skip = 0,
  charts = [];
const f = (x, n = 2) =>
    x == null || !Number.isFinite(+x) ? "—" : (+x).toFixed(n),
  pct = (x) => (x == null ? "—" : f(x * 100) + "%"),
  num = (x) => (x == null ? "—" : (+x).toLocaleString("en-US")),
  bp = (x) => f(x, 3) + " bp",
  opt = (key, label, choices) => {
    if (!state[key]) state[key] = choices[0][0];
    return (
      '<select aria-label="' +
      label +
      '" data-key="' +
      key +
      '">' +
      choices
        .map(
          ([v, t]) =>
            '<option value="' +
            v +
            '" ' +
            (v === state[key] ? "selected" : "") +
            ">" +
            t +
            "</option>",
        )
        .join("") +
      "</select>"
    );
  };
function plot(id, spec) {
  const [title, sub, labels, vals, kind, digits = 2] = spec,
    box = get(id),
    W = box.clientWidth,
    H = box.clientHeight;
  const low = Math.min(0, ...vals),
    high = Math.max(0, ...vals),
    step = (high - low || 1) / 4;
  const power = 10 ** Math.floor(Math.log10(step)),
    tick =
      ([1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 10].find((x) => x * power >= step) ||
        10) * power;
  const top = Math.ceil(high / tick) * tick || (!low ? tick : 0),
    bottom = Math.floor(low / tick) * tick;
  const n = vals.length,
    L = 54,
    R = 12,
    T = 13,
    B = 25,
    pitch = (W - L - R) / n,
    X = (i) => L + pitch * (i + 0.5),
    Y = (v) => T + ((top - v) / (top - bottom)) * (H - B - T);
  let content =
    '<svg role="img" aria-label="' +
    title +
    '" viewBox="0 0 ' +
    W +
    " " +
    H +
    '">';
  for (let t = bottom; t <= top + tick / 100; t += tick) {
    const y = Y(t);
    content +=
      '<path stroke="' +
      (Math.abs(t) < tick / 20 ? "#b1c2bf" : "#ebefee") +
      '" d="M' +
      L +
      " " +
      y +
      "H" +
      (W - R) +
      '"/><text x="' +
      (L - 8) +
      '" y="' +
      (y + 4) +
      '" text-anchor="end">' +
      Number(t.toFixed(4)) +
      "</text>";
  }
  const jump = Math.max(1, Math.ceil((n * 45) / (W - L - R)));
  vals.forEach((v, i) => {
    if (kind === "bar")
      content +=
        '<rect x="' +
        (X(i) - pitch * 0.29) +
        '" y="' +
        Math.min(Y(0), Y(v)) +
        '" width="' +
        pitch * 0.58 +
        '" height="' +
        Math.abs(Y(v) - Y(0)) +
        '" fill="' +
        (v < 0 ? "#ae522d" : "#007468") +
        '"/>';
    if (i % jump === 0)
      content +=
        '<text x="' +
        X(i) +
        '" y="' +
        (H - 4) +
        '" text-anchor="middle">' +
        labels[i] +
        "</text>";
  });
  if (page === "execution" && kind === "line") {
    const h = Y(0),
      pos = X(((vals.length - 1) * vals[0]) / (vals[0] - vals.at(-1)));
    content +=
      '<path stroke="#a94626" stroke-dasharray="4 4" d="M' +
      pos +
      " " +
      T +
      "V" +
      (H - B) +
      '"/><circle cx="' +
      pos +
      '" cy="' +
      h +
      '" r="5" fill="#a94626"/>';
  }
  if (kind === "line")
    content +=
      '<polyline stroke="#007468" fill="none" stroke-width="2.3" points="' +
      vals.map((v, i) => X(i) + "," + Y(v)).join(" ") +
      '"/>' +
      (n < 14
        ? vals
            .map(
              (v, i) =>
                '<circle r="3" fill="#007468" cx="' +
                X(i) +
                '" cy="' +
                Y(v) +
                '"/>',
            )
            .join("")
        : "");
  box.innerHTML =
    content +
    '<line y1="12" y2="' +
    (H - B) +
    '" stroke="#415c58" stroke-dasharray="3 3" visibility="hidden"/></svg><span class="tip"></span>';
  const tip = box.querySelector(".tip"),
    cursor = box.querySelector("line");
  box.onpointermove = box.onpointerdown = (e) => {
    const i = Math.max(
      0,
      Math.min(
        n - 1,
        Math.floor((e.clientX - box.getBoundingClientRect().left - L) / pitch),
      ),
    );
    tip.textContent = labels[i] + "  ·  " + f(vals[i], digits);
    tip.style.display = "block";
    tip.style.left =
      Math.max(0, Math.min(X(i) - tip.offsetWidth / 2, W - tip.offsetWidth)) +
      "px";
    cursor.setAttribute("visibility", "visible");
    cursor.setAttribute("x1", X(i));
    cursor.setAttribute("x2", X(i));
  };
  box.onpointerleave = () => {
    tip.style.display = "none";
    cursor.setAttribute("visibility", "hidden");
  };
}
function displayTable() {
  const end = Math.min(skip + 8, rows.length);
  get("body").innerHTML = rows
    .slice(skip, end)
    .map(
      (r) =>
        "<tr>" +
        r
          .map(
            (v, i) =>
              '<td class="' +
              (columns[i].includes("节约") ? (+v < 0 ? "neg" : "pos") : "") +
              '">' +
              v +
              "</td>",
          )
          .join("") +
        "</tr>",
    )
    .join("");
  get("range").textContent = skip + 1 + " – " + end + " / " + rows.length;
  get("prev").disabled = skip === 0;
  get("next").disabled = end >= rows.length;
}
function screen(title, summary, filters, stats, pair, table, note) {
  [columns, rows] = table.slice(1);
  skip = 0;
  charts = pair;
  get("main").innerHTML =
    "<h1>" +
    title +
    "</h1><p>" +
    summary +
    '</p><div class="filters">' +
    filters +
    '<button id="reset">重置</button></div><div class="stats">' +
    stats
      .map(
        ([k, v, s]) =>
          '<div class="stat"><span>' +
          k +
          "</span><b>" +
          v +
          "</b><small>" +
          s +
          "</small></div>",
      )
      .join("") +
    '</div><div class="pair">' +
    pair
      .map(
        ([t, s], i) =>
          '<section class="panel"><h2>' +
          t +
          '</h2><span class="sub">' +
          s +
          '</span><div class="figure" id="plot' +
          i +
          '"></div></section>',
      )
      .join("") +
    '</div><section class="panel"><h2>' +
    table[0] +
    '</h2><div class="rows"><table><thead><tr>' +
    columns.map((v) => "<th>" + v + "</th>").join("") +
    '</tr></thead><tbody id="body"></tbody></table></div><div class="tail"><span id="range"></span><div ' +
    (rows.length <= 8 ? "hidden" : "") +
    '><button id="prev">上一页</button> <button id="next">下一页</button></div></div></section><details class="panel"><summary>统计口径与限制</summary><p>' +
    note +
    "</p></details>";
  displayTable();
  get("prev").onclick = () => {
    skip = Math.max(0, skip - 8);
    displayTable();
  };
  get("next").onclick = () => {
    skip += 8;
    displayTable();
  };
  get("reset").onclick = () => {
    state = {};
    render();
  };
  document.querySelectorAll("select").forEach(
    (s) =>
      (s.onchange = () => {
        state[s.dataset.key] = s.value;
        render();
        document
          .querySelector('[data-key="' + s.dataset.key + '"]')
          .focus({ preventScroll: true });
      }),
  );
  redraw();
}
function redraw() {
  charts.forEach((spec, i) => plot("plot" + i, spec));
}
window.addEventListener("resize", redraw);
get("csv").onclick = () => {
  const csv = [columns, ...rows]
    .map((r) =>
      r.map((v) => '"' + String(v).replaceAll('"', '""') + '"').join(","),
    )
    .join("\r\n");
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob(["\ufeff" + csv], { type: "text/csv;charset=utf-8" }),
  );
  a.download = page + "-" + Object.values(state).join("-") + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1500);
};
function execution() {
  const controls =
    opt("pool", "股票样本", [
      ["hurdle", "等待门槛 · 236 股"],
      ["pilot", "初筛 · 47 股"],
      ["replication", "原模型 · 236 股"],
    ]) +
    opt("split", "分解维度", [
      ["month", "按月份"],
      ["symbol", "按股票"],
    ]) +
    opt("slip", "每次等待额外成本", [
      ["0", "原始成本"],
      ["0.5", "等待加收 0.5 bp"],
      ["1", "等待加收 1 bp"],
    ]);
  const t = D.execution[state.pool],
    add = +state.slip;
  const r = t.metrics.find(
    (x) =>
      x.model ===
      (add === 1
        ? "slip1"
        : add
          ? "slip05"
          : state.pool === "hurdle"
            ? "hurdle"
            : "full"),
  );
  const g = t.groups.filter((v) => v.group === "month"),
    save = (v) => v.saved - add * v.wait_filled,
    labels = g.map((v) => String(v.value).slice(-2) + "月");
  const arr = t.groups
    .filter((v) => v.group === state.split)
    .sort((a, b) =>
      state.split === "symbol" ? save(b) - save(a) : a.value - b.value,
    );
  const raw = t.metrics.find(
    (x) => x.model === (state.pool === "hurdle" ? "hurdle" : "full"),
  );
  const slipSteps = Array.from(
    { length: 11 },
    (_, i) => i * (state.pool === "hurdle" ? 0.2 : 0.1),
  );
  const breakEven = raw.saved / raw.wait_filled;
  const active = t.groups.filter((v) => v.group === "symbol").length;
  const nPos = t.groups.filter(
    (v) => v.group === "symbol" && save(v) > 0,
  ).length;
  console.assert(
    Math.abs(
      g.reduce((a, v) => a + save(v) * v.orders, 0) / r.orders - r.saved,
    ) < 1e-7,
  );
  const plotExtra = add ? " · 按成功等待扣费" : "";
  screen(
    "盘口择时能节约多少成本？",
    "同一笔 500 股委托，比较 15 秒后执行与等待至 60 秒的成本。正值代表相对固定早执行的节约。",
    controls,
    [
      [
        "每单节约",
        bp(r.saved),
        "95% 区间  " + f(r.lo, 3) + " 至 " + f(r.hi, 3) + " bp",
      ],
      [
        "模拟委托",
        num(r.orders),
        "买卖分开模拟，含 " + num(r.failed_n) + " 笔未完成",
      ],
      ["选择等待", pct(r.delayed), "每单执行成本 " + bp(r.cost)],
    ],
    [
      [
        "分月节约",
        "2023 年下半年 · bp" + plotExtra,
        labels,
        g.map(save),
        "bar",
        3,
      ],
      [
        "等待成本的盈亏平衡点",
        "每笔等待加收 " +
          f(breakEven, 2) +
          " bp 时节约归零 · 横轴为额外成本 bp",
        slipSteps.map((x) => f(x, 1)),
        slipSteps.map((x) => raw.saved - raw.wait_filled * x),
        "line",
        3,
      ],
    ],
    [
      "执行成本分解 · " + active + " 只有效股票中 " + nPos + " 只节约为正",
      [
        state.split === "symbol" ? "股票" : "月份",
        "委托数",
        "等待比例",
        "早执行 bp",
        "择时执行 bp",
        "节约 bp",
        "未完成",
      ],
      arr.map((v) => [
        state.split === "month"
          ? v.value.slice(0, 4) + "-" + v.value.slice(4)
          : v.value,
        num(v.orders),
        pct(v.delayed),
        f(v.early_cost, 3),
        f(v.early_cost - save(v), 3),
        f(save(v), 3),
        v.failed_n,
      ]),
    ],
    "外生买卖指令每五分钟到达。成交按可见十档估算，至 120 秒仍无法完成按 100 bp 计缺单成本。附加滑点只计实际完成的等待委托。每单节约是同一任务两种时机的成本差，不能累加成投资回报。初筛和复核的股票互斥，日期相同。",
  );
}

function book() {
  const controls =
    opt("pool", "股票样本", [
      ["replication", "独立复核 · 236 股"],
      ["systematic", "初筛 · 47 股"],
    ]) +
    opt("model", "预测模型", [
      ["BookNet", "BookNet 时序网络"],
      ["Tree-L1", "首档提升树"],
      ["Imbalance", "失衡逻辑回归"],
    ]) +
    opt("split", "拆分方式", [
      ["bins", "分数分组"],
      ["month", "月份"],
      ["stocks", "股票"],
    ]);
  const sel = (t) =>
      D.book[t].filter(
        (v) => v.sample === state.pool && v.model === state.model,
      ),
    r = sel("summary")[0],
    g = sel("bins"),
    labels = g.map((v) => v.bin);
  const bars = state.split === "bins",
    a = sel(state.split);
  screen(
    "方向命中与跨价差损益",
    "核对三分类、真实变价和跨价差损益。高分信号含持平命中率为 " +
      pct(r.signal_hit) +
      "，事后排除持平为 " +
      pct(r.signal_moving_hit) +
      "。",
    controls,
    [
      [
        "三分类准确率",
        pct(r.accuracy),
        "恒猜持平 " + pct(r.flat_accuracy) + " · " + num(r.n) + " 个窗口",
      ],
      [
        "非平盘方向命中",
        pct(r.moving_hit),
        "事后筛选 " + num(r.moving_n) + " 个变价窗口",
      ],
      [
        "高分信号跨价差后",
        bp(r.net_bp),
        "覆盖 " + pct(r.coverage) + " · 延迟后 " + bp(r.later_net_bp),
      ],
    ],
    [
      [
        "按分数组的方向命中率",
        "% · 持平也计未命中，横轴为原验证集百分位",
        labels,
        g.map((v) => 100 * v.hit),
        "bar",
      ],
      [
        "跨价差后的价格变化",
        "bp · 同格报价，未另扣税费及冲击",
        labels,
        g.map((v) => v.net_bp),
        "line",
      ],
    ],
    [
      "信号分解",
      [
        bars ? "分位区间" : state.split === "month" ? "月份" : "代码",
        "窗口数",
        "含平盘命中",
        "非平盘命中",
        "毛变化 bp",
        "跨价差后 bp",
      ],
      a.map((v) => [
        v.bin ?? v.month ?? v.symbol,
        num(v.n),
        pct(bars ? v.hit : v.signal_hit),
        pct(bars ? v.moving_hit : v.signal_moving_hit),
        f(v.gross_bp),
        f(v.net_bp),
      ]),
    ],
    "三分类预测取最大概率类别。方向打分用上涨概率减下跌概率。月份与股票表的命中和损益针对原验证集绝对分数前 10% 对应的阈值，窗口数为所有可评样本。分位表按各桶全体观测展示。信号时点与成交时点不同，跨价差诊断不代表交易收益。",
  );
}
function overlay() {
  const controls =
    opt("pool", "股票池", [
      ["holdout", "独立复核 · 236 股"],
      ["expansion", "初筛 · 47 股"],
      ["pooled", "合并 · 289 股"],
    ]) +
    opt("way", "交易顺序", [
      ["main", "冲高回落 · 先卖"],
      ["continuation", "强势延续 · 先买"],
    ]) +
    opt("period", "时期", [
      ["test", "2023 下半年"],
      ["validation", "2023 上半年"],
      ["development", "2022 年"],
    ]);
  const names =
    state.way === "main"
      ? [
          "main",
          "lag30",
          "half_depth",
          "impact_2bp",
          "commission_5bp",
          "mark_only",
          "stress_rebuy",
        ]
      : [
          "continuation",
          "buy_lag30",
          "buy_half_depth",
          "buy_impact_2bp",
          "buy_commission_5bp",
          "buy_mark_only",
          "buy_stress",
        ];
  const labels = ["原设定", "延迟", "半量", "冲击", "佣金", "市价", "压力"],
    desc = [
      "原设定",
      "延迟 30 秒",
      "可见量减半",
      "单边冲击 2 bp",
      "佣金 5 bp",
      "未平仓按市价",
      "未平仓压力",
    ];
  const rows = names.map((n) =>
      D.overlay.find(
        (v) =>
          v.group === state.pool && v.period === state.period && v.case === n,
      ),
    ),
    r = rows[0];
  screen(
    "有底仓的日内交易",
    "早盘相对冲击后，用已有持仓交易。收益按每次尝试的预算计算，保留没有成交、无法回补和被迫留仓的情况。",
    controls,
    [
      [
        "每次尝试净变化",
        bp(r.net_bp),
        "95% 区间 " + f(r.ci_lo) + " 至 " + f(r.ci_hi) + " bp",
      ],
      [
        "成交后胜率",
        f(r.win_pct_entered) + "%",
        "入场 " + r.entered + " 笔 · 未平仓 " + r.unclosed + " 笔",
      ],
      [
        "去掉最佳日贡献",
        bp(r.net_bp_zero_best_day),
        "固定预算分母 · " + r.active_days + " 个活跃日",
      ],
    ],
    [
      [
        "成本与成交情景",
        "每次尝试净变化 · bp",
        labels,
        rows.map((v) => v.net_bp),
        "bar",
      ],
      [
        "未平仓数量",
        "笔 · 包括已计风险准备的委托",
        labels,
        rows.map((v) => v.unclosed),
        "bar",
        0,
      ],
    ],
    [
      "模拟成交明细",
      ["情景", "尝试", "入场", "未平仓", "胜率", "毛变化 bp", "净变化 bp"],
      rows.map((v, i) => [
        desc[i],
        v.attempts,
        v.entered,
        v.unclosed,
        f(v.win_pct_entered) + "%",
        f(v.gross_bp),
        f(v.net_bp),
      ]),
    ],
    "每次最多使用 2 万元预算，卖出只动用昨日底仓，先买方案在下午卖出昨日等量股份。每次尝试净变化不是组合收益。强势延续是首组分析后的探索，合并样本重新计算横截面，不属于独立留出。",
  );
}
function cta() {
  const filters =
    opt("window", "时间区间", [
      ["forward", "2019 – 2025"],
      ["extension", "2026 年 1 – 11 月"],
    ]) +
    opt("spec", "策略与基准", [
      ["guarded", "同风控筛选 · 探索"],
      ["screen", "避开后 3 名 · 探索"],
      ["blend", "趋势与期限结构"],
      ["ridge", "岭回归 · 探索"],
      ["relative", "相对期限结构"],
    ]);
  const s = state.spec,
    ex = state.window === "extension",
    learn = ["screen", "ridge"].includes(s);
  let extra = learn
    ? opt("stress", "成本假设", [
        ["", "单边 2 bp"],
        ["_4", "单边 4 bp"],
        ["_lag2", "延迟一日"],
      ])
    : "";
  const suffix = learn ? state.stress : "",
    str = s + suffix,
    base = "long" + suffix;
  const t = s === "guarded" ? D.guarded : D.cta,
    series = (learn ? t.learn_monthly : t.monthly).filter((v) =>
      ex
        ? v.date.startsWith("2026")
        : v.date.slice(0, 4) >= "2019" && v.date.slice(0, 4) <= "2025",
    );
  const all = (learn ? t.learn_metrics : t.metrics).filter(
    (v) => v.window === state.window,
  );
  const r = all.find((v) => v.strategy === str),
    b = all.find((v) => v.strategy === base);
  const labels = series.map((v) =>
      ex ? v.date.slice(5, 7) + "月" : v.date.slice(2, 7),
    ),
    values = series.map((v) => 100 * (v[str] - v[base]));
  let a = 1,
    d = 1;
  const excess = series.map((v) => {
    a *= 1 + v[str];
    d *= 1 + v[base];
    return (a - d) * 100;
  });
  const field = ex ? "cumulative" : "cagr",
    text = ex ? "区间累计" : "复合年化";
  screen(
    "上期所十二品种组合",
    s === "guarded"
      ? "剔除后 3 名，双方采用相同的保证金、限仓与拒单假设。2019 至 2025 年日均领先 0.848 bp，20 日块区间跨零。"
      : s === "screen"
        ? "避开期限结构信号排名最低的三个品种，剩余九个按恒多风险预算。该规则来自事后分组观察。"
        : "比较同一品种池的逐合约模拟和恒多基准。切换到 2026 年查看额外区间，检查收益、回撤和市场暴露。",
    filters + extra,
    [
      [text, pct(r[field]), "同条件恒多 " + pct(b[field])],
      ["最大回撤", pct(r.max_dd), "恒多 " + pct(b.max_dd)],
      ["夏普比率", f(r.sharpe, 3), "相对恒多 Beta " + f(r.beta, 3)],
    ],
    [
      ["单月收益差", "组合减恒多 · 百分点", labels, values, "bar"],
      ["累计收益差", "分别复利后相减 · 百分点", labels, excess, "line"],
    ],
    [
      "每月表现",
      ["交易月", "组合", "恒多", "收益差（百分点）", "累计差（百分点）"],
      series
        .map((v, i) => [
          v.date.slice(0, 7),
          pct(v[str]),
          pct(v[base]),
          f(values[i]),
          f(excess[i]),
        ])
        .reverse(),
    ],
    "前推和扩展时段均为历史模拟。相对策略控制净敞口，恒多承担方向风险。低排名剔除属于事后实验，风险敞口接近恒多。月度曲线用各月净回报连乘，回撤与夏普使用日度账本。额外样本未覆盖完整自然年。",
  );
}

function news() {
  const controls =
    opt("method", "分流规则", [
      ["capped", "低分差且设日上限"],
      ["margin", "按分差填满名额"],
      ["conflict", "模型分歧加权"],
    ]) +
    opt("group", "统计范围", [
      ["all", "全部测试新闻"],
      ["outside_feb", "剔除 2 月"],
      ["unseen", "未见代码"],
    ]) +
    opt(
      "cap",
      "每日预算",
      [2, 1, 5, 10, 20].map((v) => [String(v), "每天最多 " + v + " 篇"]),
    );
  const a = D.news.filter(
      (v) =>
        v.split === "test" &&
        v.method === state.method &&
        v.group === state.group,
    ),
    r = a.find((v) => v.capacity === +state.cap),
    labels = a.map((v) => v.capacity + "篇");
  screen(
    "有限人手下的新闻复核",
    "按日末完整稿件排序，估算每天最多复核几篇能发现多少情绪分类错误。未见代码和月份切片沿用原队列。",
    controls,
    [
      [
        "实际送审",
        num(r.reviewed) + " 篇",
        "共 " + num(r.n) + " 篇 · 送审率 " + pct(r.review_share),
      ],
      [
        "覆盖误判",
        r.caught + " / " + r.errors,
        "按日随机送审预计 " + f(r.random_expected, 1) + " 篇",
      ],
      [
        "送审中误判比例",
        pct(r.precision),
        "未送审准确率 " + pct(r.auto_accuracy),
      ],
    ],
    [
      [
        "每日名额与总送审量",
        "篇 · 当天闲置名额不顺延",
        labels,
        a.map((v) => v.reviewed),
        "bar",
        0,
      ],
      [
        "覆盖全部误判的比例",
        "% · 横轴为每日最多复核数",
        labels,
        a.map((v) => v.coverage * 100),
        "line",
      ],
    ],
    [
      "人力情景",
      ["日上限", "实际送审", "误判数", "随机期望", "误判召回", "未送审准确率"],
      a.map((v) => [
        v.capacity,
        v.reviewed,
        v.caught,
        f(v.random_expected),
        pct(v.coverage),
        pct(v.auto_accuracy),
      ]),
    ],
    "2023 年 55 个有稿日，数量高度集中在 2 月。分差指分类器前两类的决策分差，阈值从 2022 年验证集估计。分流衡量文本误判的集中程度，实际纠错依赖人工复核。",
  );
}
function risk() {
  const controls = opt(
    "model",
    "风险预测模型",
    [
      "Risk",
      "Tree_AM",
      "Tree_full",
      "AM",
      "HAR",
      "HAR_AM",
      "Gamma_AM",
      "Contest",
    ].map((n) => [n, n === "AM" ? "直接套用上午方差" : n]),
  );
  const a = D.risk.filter((v) => v.model === state.model && v.window !== "all"),
    r = D.risk.find((v) => v.model === state.model && v.window === "all"),
    labels = a.map((v) => v.window.slice(-2) + "月");
  screen(
    "每天四个午后风险预警",
    "按预测方差与该股过去 252 个观测日的风险阈值之比排序，每天午休选择四只股票。比较数值误差和预警命中。",
    controls,
    [
      [
        "方差损失 QLIKE",
        f(r.qlike, 4),
        "越小越好 · " + num(r.observations) + " 个股票日",
      ],
      [
        "预警准确率",
        pct(r.precision),
        r.alerts + " 次预警中 " + r.hits + " 次命中",
      ],
      [
        "高风险事件召回",
        pct(r.recall),
        r.events + " 次事件 · 基础发生率 " + pct(r.base_rate),
      ],
    ],
    [
      [
        "预警准确率",
        "% · 2026 年 1 月至 7 月",
        labels,
        a.map((v) => v.precision * 100),
        "bar",
      ],
      [
        "预测方差与实现方差合计比",
        "% · 100% 表示总量一致",
        labels,
        a.map((v) => v.variance_ratio * 100),
        "line",
      ],
    ],
    [
      "逐月风险表现",
      ["月份", "QLIKE", "高风险事件", "预警数", "命中", "准确率", "召回率"],
      a.map((v) => [
        v.window,
        f(v.qlike, 4),
        v.events,
        v.alerts,
        v.hits,
        pct(v.precision),
        pct(v.recall),
      ]),
    ],
    "阈值为历史午后方差第 90 百分位，不包含当日。原版 20 只股票的新增日期，固定股票池可能带来偏差。风险模型按历史方差损失校准。Contest 按百分比误差校准。",
  );
}
function render() {
  ({ execution, book, cta, overlay, news, risk })[page]();
}
function route() {
  page = Object.hasOwn(tabs, location.hash.slice(1))
    ? location.hash.slice(1)
    : "execution";
  state = {};
  document
    .querySelectorAll("nav a")
    .forEach((a) =>
      a.setAttribute("aria-current", a.hash === "#" + page ? "page" : "false"),
    );
  get("trail").textContent = tabs[page][0];
  get("paper").href = repo + tabs[page][1];
  document.title = tabs[page][0] + " · China Quant Lab";
  render();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);
route();
