# 论文交付物保存核查（2026-11-24）

> 2026-12-01 注：本文件是 2026-11-24 的历史核查快照。其中提到的 `redo7/all_{fresh,stale}.csv` 已被 `redo8/all_{fresh,stale}.csv` 取代并移出本包，`paper/README.md` 与旧稿目录也已不在 `paper/` 内；现行权威结果以根 `README.md` §5 与 `PROVENANCE.md` 为准。

针对"论文里的实验，结果文件和实验程序是否都留下来了"逐项核查。结论先说：**八张表、三张图的数据文件全部在盘；缺的是三个驱动/配方，已补两个，剩一个只补到"设计可重建、数值不能逐位复现"。**

## 一、逐项对照

| 论文对象 | 数据文件 | 程序 | 配方是否成文 | 状态 |
|---|---|---|---|---|
| `tab:scen` | `data/real/mask_fields*.npz`（掩膜）+ 各 CSV 的 `drift_u/drift_v` 列（-0.191/0.054、-0.230/-0.018、-0.239/0.577、-0.156/0.685 m/s） | `experiments/run_real_field.py` 的 `SCENARIOS` + `PRIOR_OFFSET` | 无独立生成脚本，但数可寻：延迟 = 偏移/流速（400/0.191≈34 min） | 可核，无数值造假风险 |
| `tab:const` | 无（模型常数） | `config/usv.yaml`、`config/usv_scale6.yaml`、`add_slick.py` 常量 | — | 代码即来源 |
| `tab:budget` | `results/real_field/stage1/real/error_budget.json` | `experiments/theory_error_budget.py` | 脚本自带 | 可复现（本次未重跑，JSON 与表一致：11.2/0.60、11.7/0.59…） |
| `tab:main` | `results/redo7/all_{fresh,stale}.csv`（论文现值）、`results/redo8/…`（本次新跑） | `experiments/run_real_field.py` + `make_numbers.py` | 已写（`paper/README.md`） | 原表可复现为主；新表见第三节 |
| `tab:cost` | 同上，取 effort 列 | 同上 | 已写 | 同上 |
| `tab:alt` | `results/real_field/alt_matrix_20261124/alt_*.csv` + `alt_summary.csv` + 逐次 log | `run_real_field.py`（`MATRIX=1 SWEEP=1`） | 目录内 README 完整（含被弃的 along-current 变体） | 逐位可复现（已实测 M1 calm） |
| `tab:tpl` | `results/redo7/tpl2_{fresh,stale}_{none,threshold,occlude}.csv`（48 行/文件）+ `logs/tpl2_*.log` | `run_real_field.py`（`TEMPLATE_DEGRADE=`） | **原先没写**，本次补进 `paper/README.md` | 数据+程序齐，配方已补齐 |
| `tab:real` | `results/redo7/fc_0..9.csv`、`stage1/real/baselines/*.csv`、`stage1/real/b5p_v2/*.csv` | `run_real_field.py`（`SCALE_RUN=1 USV_CONFIG=usv_scale6.yaml ADD_MESH=75 ADD_HALF=900`） | **原先的配方是错的**：缺这四个开关，照抄会跑出 2 km、125 m 格子 | 已改；"earlier planner" 行仍不可复现（老 build 已不存在，`repro_check/NOTES.md` 有记录） |
| Fig. 1(a)(b) | `results/fig2/dump/t0060|t0120|t0180.npz` | `add_slick.py` 在 `ADD_DUMP_DIR` 下自写帧 | **原先没写**，本次补 | 已补 |
| Fig. 1(d) | `results/fig2/trace_v2/`（8 任务 npz + `traces.csv` + manifest + 代码快照） | `experiments/run_fig2_traces.py`（已固定 `VMAX=2`） | 脚本自带 | 逐位可复现 |
| Fig. 2(a)(b) | `results/fig2/grid/*.csv`（16 个 = 4 偏移 × 4 流速） | `run_real_field.py`（`FLOW_SCALE` 确被 `src/env/real_field.py:93` 读取） | 已写 | 可复现 |
| Fig. 2(c) | `redo7/all_*.csv` | `plot_panels.p1` | 已写 | 可复现 |
| Fig. 2(d) | **`results/sweep_all.csv` 没有生成脚本**（780 行，含 `panel`、`x` 两列，仓库里没有任何程序引用或产生它） | 本次补写 `experiments/run_sweep_bands.py` | 已写 | **ADD/B1 逐位可复现，B3 不能**，见第四节 |
| Fig. 3 | `redo7/all_*.csv`、`tpl2_*.csv`、`fc_*.csv`、`stage1/real/` | `plot_panels.p3` | 已写 | 随上游 |

## 二、本次补的文件

- `experiments/run_sweep_bands.py`：按 `sweep_all.csv` 自身结构反推的两条扫带（`flow` 360 行、`offset` 420 行），调用同一个 driver，输出 `results/sweep_all_rerun.csv`。
- `paper/README.md` 的 Rebuild order 全段重写：加 `VMAX=2`、加 tpl 与 dump 配方、修好场尺度命令、加扫带与预算脚本。

## 三、主表重跑（`results/redo8/`）

命令：`VMAX=2 SCEN=M1,M2,M3,M4 ADD=1 PRIOR_REGIME=fresh|stale OUT_CSV=results/redo8/all_$reg.csv run_real_field.py 5`。

- 五个基线与归档**逐位相同**（B1 273.2/513.0、B2 261.1/502.7、B3 493.2/656.6、B5 154.6/218.1、B5′ 44.7/52.0）。
- ADD：31/40 单元逐位相同，9 个单元的偏差与 `probe_1124` 完全一致（说明偏差是当前代码的确定性行为，不是随机）。
- 制度级：fresh 轮次 3.20（同）、t90 367（原 375）、样本 107（原 109）、距离 3025（原 3128）、误差均 66.2（原 65.8）；stale 轮次 6.35（原 6.8）、t90 597（原 607）、样本 168（原 169）、距离 5188（原 5353）、误差均 69.5（原 70.1）。
- 逐掩膜中位（新｜原）：fresh M1 36|38、M2 58|58、M3 82|86、M4 67|67；stale M1 65|65、M2 81|82、M3 46|52、M4 62|62。

论文现值来自归档；2026-11-24 晚已整体切换为 `redo8`（改动清单见 `审计报告_投稿前补强.md` §5b）。

## 四、Fig. 2(d) 的两个已知问题

1. 反推的设计已核对：`flow` 面板 = 流速 {0.5,0.75,1.0,1.25,1.5,2.0} × 偏移 {400,500} m × M1,M2 × 5 种子 × {ADD,B1,B3}；`offset` 面板 = 偏移 0…450 m（75 步）× M1–M4 × 5 种子 × {ADD,B1,B5}。
2. 单格实测（M1/flow 0.5/offset 400/seed 0）：ADD 70.285748 m / 476 s / 145 样本、B1 492.214494 m — 与归档逐位相同；**B3 305.0 vs 归档 332.3**。B3 在缩放流场下走的路与归档不同，说明归档那次用的是 B3 的早期版本。ADD 与 B1 两条带可重建，B3 带只能沿用归档。
3. 若要让 Fig. 2(d) 完全由现存代码生成，得接受 B3 带的小幅改动，或把 B3 的流场依赖改回去——两件都需要作者决定。
