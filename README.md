# nba-p014-data

NBA P-014 每日纯统计预测报告、校准看板与移动端实时追踪面板（**纯统计模式，不做实盘自动下单，历史余额 `$972.57` 冻结不动**）。

## 快速访问

- **手机端实时追踪看板**：[打开 tracker.html (v2.7)](https://junhuiguo12-svg.github.io/nba-p014-data/tracker.html)
- **每日静态校准报告**：[查看 nba_p014_report.html (v1.0)](https://raw.githubusercontent.com/junhuiguo12-svg/nba-p014-data/main/nba_p014_report.html)
- **当日总览仪表盘**：[查看 nba_p014_dashboard.png](https://raw.githubusercontent.com/junhuiguo12-svg/nba-p014-data/main/nba_p014_dashboard.png)
- **预测数据 JSON**：[prob_predictions.json](https://raw.githubusercontent.com/junhuiguo12-svg/nba-p014-data/main/prob_predictions.json)

## 仓库文件说明

| 文件 | 说明 |
| :--- | :--- |
| `tracker.html` | 移动端轻量级实时追踪看板（v2.7），支持手动录入买入区间、本地缓存、一键拉取最新模型与 ESPN 实时比分/DraftKings 滚球盘口（id=200 Live Odds），每 30 秒自动刷新进行中比赛并给出 HOLD / WATCH / SELL 参考建议。 |
| `prob_predictions.json` | 每日模型输出数据，包含 Ridge + LightGBM 融合均值（`mu`）、波动率（`sigma`）、分档概率、Edge、Fractional Kelly、以及基于 `Pace10` 的经验 70% 区间与伤病锚定字段。 |
| `nba_p014_report.html` | 历史结算与校准报告（v1.0），包含残差分布、不同半宽命中率对比与比赛追踪明细表。 |
| `nba_p014_dashboard.png` | 当日总分预测区间与校准指标总览图。 |

## 核心算法与风控逻辑

- **概率分布**：基于历史常规赛训练的 **85% Ridge + 15% LightGBM** 融合预测，采用重尾 **Student-t（df=6）** 分布估算区间命中率。
- **赛前中心点与经验半宽**：
  - 健康盘（`NORMAL`）：使用 `Ridge+LGB` 融合均值与二元公式中心的 50/50 平滑值。
  - 极端缺核盘（`EXTREME_CORE_OUT`）：按 `0.7 × consensus_total + 0.3 × 融合中心` 锚定市场盘口，降低突发伤病带来的误差。
  - `Pace10` 动态半宽：`< 99.0` 取 `±17.7`；`99.0–100.6` 取 `±19.5`；`> 100.6` 取 `±20.6`。
- **盘中动态修正（`tracker.html`）**：结合实时节奏权重、三分命中率极端偏离回归、基于分差与 Live Spread 的平滑打花降速折损，以及末节胶着局的战术犯规加成。

## 声明

本项目仅包含公开赛程统计与模型输出结果（不包含核心训练源码、数据库或 API 密钥），所有概率、区间与保留/卖出提示仅作纯统计研究与校准参考，不构成任何交易指令。
