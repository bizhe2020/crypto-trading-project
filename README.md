# AI-trading（美股 ETF 轮动分支：us-stock-rotation）

本分支专用于 **AI-trading** 项目的**美股 ETF 轮动研究全过程与实盘信号 CLI**（已剥离加密货币 / OKX 永续合约模块，实盘信号与研究均使用纯正总回报口径且严格零未来函数）。

## 1. 仓库分支结构

| 分支 | 定位与职责 | 内容说明 |
| :--- | :--- | :--- |
| **`us-stock-rotation`**（当前） | **美股 ETF 轮动全流程研究与实盘信号 CLI** | 完整 9 阶段美股轮动研究、回测对比、极限审计与实盘调仓命令行 |
| **`crypto-trading`** | **加密货币与 OKX 量化研发分支** | 纯加密货币实盘执行与研究代码、OKX 趋势投票篮子与 BTC scalp 测试 |
| **`main`** | **东京实盘部署兼容分支（保持未改动）** | 原生 `2ba3ade` 基线，保障东京服务器线上 `systemd` 服务无中断运行 |

---

## 2. 美股 ETF 轮动研究演进索引（9 个完整研究模块）

所有美股轮动研究脚本均位于 `research/basket_legs/`，默认读取 `var/tmp/us_etf_spot/` 本地缓存日线（含分红再投资 `tr_open / tr_low / tr_close`），并严格执行 `T` 日收盘生成信号、`T+1` 或 `15:55` 盘尾执行与 `T-1` FRED 利率滞后对齐：

| 阶段 | 研究脚本 | 核心主题 |
| :--- | :--- | :--- |
| 1 | `research/basket_legs/us_etf_spot_study.py` | 美股现货 ETF (`QQQ + GLD + SHY/BIL`) 与 OKX 永续篮子资金费对比基线 |
| 2 | `research/basket_legs/qqq_shy_param_search.py` | `QQQ/GLD/SHY` 趋势投票与 `SMA200` 迟滞带参数探索 |
| 3 | `research/basket_legs/mdd30_optimizer.py` | `F2-Opt` 宏微观联合刹车（`DGS2 105d` + `VIX/VIX3M`）与 `MDD <= 30%` 优化 |
| 4 | `research/basket_legs/broker_beat_email_study.py` | 零融资券商现金账户 `Arch2A TQQQ` 机制构建与跨市场比较 |
| 5 | `research/basket_legs/soxl_mechanism_study.py` | `M2 SOXL`（`SOXX` 波动目标、双均线与相对强弱节流及非对称死区）机制研究 |
| 6 | `research/basket_legs/soxl_max_return_study.py` | `Fam4` / `Fam5` 三维接力与逆周期共担防线（`SOXL/TECL/TQQQ + UGL + TMF`） |
| 7 | `research/basket_legs/relay_limit_audit.py` | 11 项受控消融、走步过拟合审计与 `±15%` 蒙特卡洛稳健高原验证 |
| 8 | `research/basket_legs/capital_entry_allocator.py` | 100 万起始资金自定位、入场时机与单向棘轮建仓资金分配优化 |
| 9 | `research/basket_legs/hidden_risks_10x_shield_study.py` | 9 大隐含结构性风险形式化定理证明、对抗反例验证与 `Fortress-Shield-10x` 架构 |
| 10 | `research/basket_legs/fp_system_audit.py` | 第一性原理全库架构审计、历史基线阶梯、Kelly / FINRA-4210 爆仓与可行性下界证明 |
| 11 | `research/basket_legs/fp_fast_recovery_engine.py` | 纯美股 ETF 去毒快恢复引擎（软锯齿节流、抛物线冻结、确认 V 底重启与通胀轮动） |
| 12 | `research/basket_legs/fp_hyper_compound_engine.py` | 跨市场正交超级周期接力 (`IBIT/BITX`)、FINRA-4210 温和牛杠杆叠加、`CME NQ=F` 与幸存者偏差审计 |
| 13 | `research/basket_legs/fp_unified_first_principles.py` | 4 柱正交低回撤合成引擎 (`SOXL/TECL/TQQQ + UGL/TMF/XLE + IBIT + IEF ZIRP-Detox`) 与总览报告 |

辅助公用模块：`strategy/trend_vote.py`（5 规则趋势投票与 `SMA200`）、`scripts/fetch_public_etf_history.py`、`research/qqq_leg/study.py`、`research/time_in_market/explore.py`、`research/time_in_market/sim_basket_liquidation.py`。

---

## 3. 实盘信号生成 CLI（`scripts/ops/us_etf_signal.py`）

只读读取本地 `var/tmp/us_etf_spot/`，生成精确到整数股的先卖后买调仓清单：

```bash
# 1. Fam5 三维动量接力（ultra / lowdd / balanced / strict / max_wealth，零融资 1.0x）
python3 scripts/ops/us_etf_signal.py --profile broker_relay --relay-mode ultra --capital 1000000

# 2. 两层闭环 Fortress-Shield（10x_cut / 5x_cut / 3x_cut 纯 1x 现货护盾；1x_core 去毒成长核）
python3 scripts/ops/us_etf_signal.py --profile fortress_shield --risk-tier 10x_cut --capital 1000000 --rolling-dd 0.0

# 3. MDD<=30% 稳健组合 (F2-Opt) 与单核心 SOXL/TQQQ 模式
python3 scripts/ops/us_etf_signal.py --profile mdd30 --capital 100000
python3 scripts/ops/us_etf_signal.py --profile broker_soxl --soxl-mode strict --capital 100000

# 4. 第一性原理统一架构（orthogonal_lowdd / pure_etf / ultra_short_uw / supercycle_1x / supercycle_2x / finra_overlay）
python3 scripts/ops/us_etf_signal.py --profile first_principles --fp-mode orthogonal_lowdd --capital 1000000
python3 scripts/ops/us_etf_signal.py --profile first_principles --fp-mode pure_etf --capital 1000000
```

---

## 4. 本地缓存与单元测试验证

- **日线及宏观缓存目录**：`var/tmp/us_etf_spot/`（已被 `.gitignore` 忽略，包含美股 1x/2x/3x ETF、宏观指标及研究输出 JSON）。
- **运行全套美股分支单元测试**：
  ```bash
  python3 -m pytest -q
  ```
  包含 11 个测试文件：`tests/test_us_daily_dedupe.py`、`tests/test_us_etf_spot.py`、`tests/test_qqq_shy_param_search.py`、`tests/test_mdd30_optimizer.py`、`tests/test_broker_beat_email.py`、`tests/test_soxl_mechanism.py`、`tests/test_soxl_max_return.py`、`tests/test_relay_limit_audit.py`、`tests/test_capital_entry_allocator.py`、`tests/test_hidden_risks_10x_shield.py`、`tests/test_fp_first_principles.py`。
