# AI-trading（美股 ETF 轮动分支：us-stock-rotation）

本分支专用于 **AI-trading** 项目的**美股 ETF 轮动研究全过程与实盘信号 CLI**（已剥离加密货币 / OKX 永续合约模块，实盘信号与研究均使用纯正总回报口径且严格零未来函数）。

## 1. 仓库分支结构

| 分支 | 定位与职责 | 内容说明 |
| :--- | :--- | :--- |
| **`us-stock-rotation`**（当前） | **美股 ETF 轮动全流程研究与实盘信号 CLI** | 完整 9 阶段美股轮动研究、回测对比、极限审计与实盘调仓命令行 |
| **`crypto-trading`** | **加密货币与 OKX 量化研发分支** | 纯加密货币实盘执行与研究代码、OKX 趋势投票篮子与 BTC scalp 测试 |
| **`main`** | **东京实盘部署兼容分支（保持未改动）** | 原生 `2ba3ade` 基线，保障东京服务器线上 `systemd` 服务无中断运行 |

---

## 2. 美股 ETF 轮动研究演进索引（完整 19 个研究模块）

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
| 14 | `research/basket_legs/fp_v3_data_universe.py` | **FP-v3** 27.9 年 (`1999–2026`, `6,976` 日) 52 资产全危机无幸存者偏差数据集与严格因果拼接 |
| 15 | `research/basket_legs/fp_v3_impossibility_and_anti_overfit.py` | **FP-v3** 同步 `10x` 收益 / `÷10` 回撤数学不可能性定理（Magdon-Ismail + DSR）、`96→5` 参数简化与 7 闸反过拟合库 |
| 16 | `research/basket_legs/fp_v3_zero_cliff_orthogonal_core.py` | **FP-v3** 一档 `v3_fortress_mdd_div10` (`28y MDD=9.52%`) 与二档 `v3_balanced_1x` (`18.85% MDD`, `PBO=1.24%`) |
| 17 | `research/basket_legs/fp_v3_pareto_10x_accelerator.py` | **FP-v3** 三档 5 柱加速引擎（`IBIT` 1x / CME 期货 `ES=F/NQ=F/GC=F/ZN=F + BIL` / FINRA 4210 零强平 + BTC S 曲线折价） |
| 18 | `research/basket_legs/fp_v3_unified_pareto.py` | **FP-v3** 全景三档帕累托合成、`FP-v2` 1999–2026 历史回测审计与实盘周频信号接口 |
| 19 | `research/basket_legs/fp_v4_critical_audit_and_engine.py` | **FP-v4（最新主推）** 全历史策略法医审计（修正期货展期双计利息、违规跨账户保证金与宏观三重刹车失速）及零魔法阈值 4 柱正交超额趋势风险平价引擎 |

### FP-v4（最新主推：1999–2026 法医级审计修复 + 零魔法阈值正交超额趋势风险平价）

FP-v4 对 `Fam5 / FP-v2 / FP-v3` 进行了严格法医审计，修复了 `FP-v3 Gear 3B` 中 Yahoo 未复权连续期货展期跳空 + `BIL` 双重计息偏差、现货 Reg-T 与 CME 期货违规跨账户质押（`3,856` 日现货 `>1.0x`）、2007 前 `BIL` 代理虚增及三重宏观刹车失速，并用 **0 阈值参数**的多周期无风险超额夏普符号（`mean_h(z_h) > 0`）+ `EWMA(20d)` 收缩协方差平价 + 10 日分批平滑重构双实盘合法通道（`T+1 Open` 成交，`0` 次日内维持保证金违约）：

- **纯现金 1.0x ETF 账户（零融资、零期货、任意券商可跑）**：
  - 等 `FP-v3 Gear 2` 回撤（`MDD = 18.86%`）：`v4_cash_accel` 实现 **`13.67%` 年化 / `34.86x` 终值**（相比 `FP-v3 Gear 2` `8.11% / 8.69x`，**累计净利润提升 `4.40x`**）。
  - 等 `main` 分支 OKX 实盘策略回撤（`2005–2026, MDD = 35.58%`）：`V4_Cash1x_4Pillar` 实现 **`23.53%` 年化 / `102.64x` 终值**（相比 OKX 实盘基线 `11.44% / 10.73x`，**回撤不变下累计净利润提升 `10.44x`**）。
- **合规隔离 CME 期货 + BIL 国债抵押 + 现货 IBIT 账户（`现货 + 期货初始保证金 <= 95%`，零融资借款）**：
  - 等 `FP-v3 Gear 2` 回撤（`1999–2026, MDD = 18.86%`）：`v4_futures_balanced` 实现 **`14.98%` 年化（`Excess Sharpe = 1.03`）/ `47.91x` 终值**（累计净利润 `6.10x`；纯传统无加密 `v4_futures_core_exbtc` 达 `12.68%` 年化 / `27.39x` 终值）。
  - 等 OKX 实盘策略回撤（`2005–2026, MDD = 35.59%`）：`v4_futures_okx_match` 实现 **`29.03%` 年化（`Excess Sharpe = 1.09`）/ `266.46x` 终值**（**回撤不变下累计净利润提升 `27.27x`**；`1999–2026` 全周期 `26.99%` 年化 / `752.72x` 终值）。
- **FP-v4 + 4Pillar 闭环动态涡轮引擎（三票科技芯片领涨表决 × 双 1 年滚动回撤熔断）**：
  - **`dyn65`（纯现货稳健甜点，`v4_cash_growth` + `≤65% 4Pillar_LowDD`, `CB 18%→30%`）**：`1999–2026` `24.11%` 年化 / `2003–2026` **`27.09%` 年化** / `2010–2026` **`34.55%` 年化**，全 28 年最大回撤 **`-24.56%`**。
  - **`plan_a_safe`（纯现货防末日顶配，`v4_cash_growth` + `≤100% 4Pillar_Full`, `CB 20%→36%`）**：`1999–2026` **`29.42%` 年化 (`1,274x`)** / `2003–2026` **`34.10%` 年化** / `2010–2026` **`44.78%` 年化 (`MDD -29.30%`)**；连“2000 科技 `-83%` + 2022 股债币同崩”合成三杀极限测试也锁在 `-48.54% < 50%`。
  - **`plan_a`（纯现货凯利顶配，`v4_cash_okx_match` + `≤100% 4Pillar_Full`, `CB 26%→44%`）**：`1999–2026` **`31.62%` 年化 (`2,032x`)** / `2003–2026` **`36.64%` 年化** / `2010–2026` **`47.21%` 年化**，历史全 28 年最大回撤 **`-44.26%`**。
  - **`plan_c_safe` / `plan_c`（CME 期货底仓 + `≤80% 4Pillar_Full` 满功率涡轮，`0` 次盘中强平）**：`plan_c_safe` 全 28 年 `29.34%` 年化 / `-31.16%` MDD（三杀测试 `-45.74%`）；`plan_c` 全 28 年 **`36.02%` 年化 (`5,055x`)** / `2010–2026` **`50.73%` 年化** / 历史最大回撤 `-36.53%`。

### FP-v3（1999–2026 零过拟合 28 年全危机帕累托三档总览）

FP-v3 将硬编码常量/阈值从 **96 个** 压缩至 **5 个通用连续参数**（`tau_z=1.0`, `gamma=2.5`, `corr_shrink=0.25`, `l1_deadband=0.05`, 单一风险档位 `target_vol`），采用周五低频评估与 5% L1 死区，消除科技/利率窗口过拟合后在 `1999-03-15 .. 2026-12-04`（含 Dot-Com `-83%` 与 2008 GFC `-55%`）形成连续帕累托三档（`T+1 Open + 10bp` 含全部融资/手续费）：

- **Gear 1 (`v3_fortress_mdd_div10`)**：27.9 年 `MDD = 9.52%`（收盘 `8.46%`），**全部 7 个历史时代均为正收益**，相比 `SOXL`/`QQQ`/`v2` 降低回撤 `8x–10.5x`。
- **Gear 2 (`v3_balanced_1x`)**：纯传统 ETF `1.0x` 无 BTC (`1999–2026`: `8.11%` 年化 / `18.85%` MDD；`2025–2026 盲测`: `+16.14%` / `11.23%` MDD；`Ex_Tech_All` 仍稳健正收益 `+7.31%`)。
- **Gear 3A (`v3_pareto_accel_1x`) & Gear 3B (`v3_futures_finra`)**：加入 BTC 第 5 支柱与 `CME 期货 + BIL` 国债抵押效率后，`Gear 3B` 实现 `1999–2026` **`25.22%`** / `2015–2026` **`34.06%`** / `2025–2026 盲测` **`+43.90%` (`Calmar=1.94`)** 年化收益，**27.9 年 `0` 次 FINRA 强平**，即使 BTC 超额漂移归零（`btc_0pct_zero_excess_drift`）依然保持 `+21.12%`（1999–2026）/ `+24.05%`（2015–2026）复利增长。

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

# 4. 第一性原理 FP-v2（orthogonal_lowdd / pure_etf / ultra_short_uw / supercycle_1x / supercycle_2x / finra_overlay）
python3 scripts/ops/us_etf_signal.py --profile first_principles --fp-mode orthogonal_lowdd --capital 1000000

# 5. 第一性原理 FP-v3 零过拟合 28 年帕累托三档（v3_fortress_mdd_div10 / v3_balanced_1x / v3_pareto_accel_1x / v3_futures_finra）
python3 scripts/ops/us_etf_signal.py --no-refresh --profile first_principles --fp-mode v3_balanced_1x --capital 1000000

# 6. 最新主推 FP-v4 合规正交超额趋势风险平价与闭环动态涡轮（支持一键拉取最新日线 --refresh 与自动回撤计算 --peak-nav）
python3 scripts/ops/v4_signal.py --refresh --preset plan_a_safe --capital 100000 --peak-nav 100000
python3 scripts/ops/v4_signal.py --refresh --preset plan_a --capital 100000 --peak-nav 100000
python3 scripts/ops/v4_signal.py --refresh --preset dyn65 --capital 100000 --peak-nav 100000
python3 scripts/ops/v4_signal.py --refresh --preset plan_c_safe --capital 1000000 --peak-nav 1000000
python3 scripts/ops/v4_signal.py --mode v4_cash_accel --capital 1000000
python3 scripts/ops/v4_signal.py --mode v4_futures_balanced --capital 1000000
python3 scripts/ops/us_etf_signal.py --no-refresh --profile first_principles --fp-mode v4_futures_balanced --capital 1000000
```

---

## 4. 本地缓存与单元测试验证

- **日线及宏观缓存目录**：`var/tmp/us_etf_spot/`（已被 `.gitignore` 忽略，包含美股 1x/2x/3x ETF、27.9 年多危机资产、宏观指标及研究输出 JSON）。
- **运行全套美股分支单元测试**：
  ```bash
  python3 -m pytest -q
  ```
  包含 13 个测试文件（50 项测试）：`tests/test_us_daily_dedupe.py`、`tests/test_us_etf_spot.py`、`tests/test_qqq_shy_param_search.py`、`tests/test_mdd30_optimizer.py`、`tests/test_broker_beat_email.py`、`tests/test_soxl_mechanism.py`、`tests/test_soxl_max_return.py`、`tests/test_relay_limit_audit.py`、`tests/test_capital_entry_allocator.py`、`tests/test_hidden_risks_10x_shield.py`、`tests/test_fp_first_principles.py`、`tests/test_fp_v3_deoverfit.py`、`tests/test_fp_v4_audit_and_engine.py`。
