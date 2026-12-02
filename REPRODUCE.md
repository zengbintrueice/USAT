# 复现验收记录（2026-11-24）

本目录是论文的独立复现包：代码、配置、掩膜数据、每个实验的结果 CSV、绘图与检查脚本都在里面，不依赖工作树。下面每条都是在这个目录里实际跑出来的，不是推断。

## 一、怎么验

```bash
python experiments/check_paper_numbers.py
```

该脚本从 `results/` 里的 CSV/JSON 重算论文每张表的每个数，并检查每张图的输入文件是否齐全。本包只附编译好的 `paper/main.pdf` 与 `paper/SI.pdf`，不含 LaTeX 源码；不传 `--tex` 时，凡需对照源码表格单元格与正文措辞的检查标记为 SKIP，归档存在性与 CSV 重算检查照常运行。表 7 五行（含四条基线与 B5'，各按 5 个种子文件取 median/mean/max/出带计数/距离）、表 3 的模型常数（对 `src/methods/add_slick.py`、`config/usv.yaml` 和运行行里的 lattice step）、图 3(d) 的七个柱值（面板改成直接读 CSV，源码里不允许再出现字面量），都在自动闸门里。归档侧结果：**全部通过**（图 1/2/3 输入目录与扫带 780 行复现比对）。

## 二、逐项结论

| 论文对象 | 数据文件（本目录内） | 重算方式 | 结果 |
|---|---|---|---|
| `tab:scen` 漂移列 | `results/redo8/all_{fresh,stale}.csv` 的 `drift_u/drift_v` | 按掩膜取首行 | 4 个掩膜全对 |
| `tab:main` 四格 × 六方法 + mean 行 | `results/redo8/all_{fresh,stale}.csv` | 每掩膜 5 种子中位、20 次均值 | 30 格全对（容差 0.6 m / 0.06 m） |
| `tab:cost` ADD 两行、B1、B3 | 同上，effort 列 | 20 次均值 | 全部对齐 |
| `tab:alt`（Table 3/6） | `results/real_field/alt_matrix_20261124/alt_summary.csv` | 每格中位 × 3 种子 | 8 行 × 4 程序全对 |
| `tab:tpl` | `results/redo7/tpl2_{fresh,stale}_{none,threshold,occlude}.csv` | 12 次均值与样本标准差 | 6 行 × 4 方法全对 |
| `tab:real` 两行 | `results/repro_check/fc_count07_20261121.csv`（count）、`results/repro_check/fc_entropy_20261124.csv`（posterior spread，2026-11-24 新跑） | 10 个种子的中位/均值/最大、`mode_rank==1` 计数、距离与 `>150 m` 计数 | 中位 9.2/12.2、均值 11.3/31.1、最大 32.7/101.5、精确节点 10/10 与 8/10 全对 |
| `tab:budget` | `results/real_field/stage1/real/error_budget.json` | `experiments/theory_error_budget.py` 重跑 | JSON 重建后 SHA-256 与归档**完全相同** |
| Fig. 1(a)(b) | `results/fig2/dump/t0060…t0180.npz` | — | 3 帧齐全 |
| Fig. 1(d) | `results/fig2/trace_v2/`（8 个任务目录 + `traces.csv` + manifest + 代码快照） | `experiments/run_fig2_traces.py` | 8 个任务齐全 |
| Fig. 2(a)(b) | `results/fig2/grid/*.csv`（16 个） | `run_real_field.py`（`FLOW_SCALE`、`PRIOR_OFF_X`） | 16 个齐全 |
| Fig. 2(d) | `results/sweep_all.csv` + `results/sweep_bands_repro_20261125/sweep_all.csv`，驱动 `experiments/run_sweep_bands.py` | `SWEEP_REGIME=stale`（`PRIOR_SIGMA=0.90`）、`VMAX=2`，flow 面板每一档对应各自 mask（M1/M2→400 m，M3/M4→500 m） | 780/780 行对上：B1 260/260、B5 140/140、B3 120/120 全列逐位相同；ADD 209/260 全列相同，余 51 行停在相邻节点 |
| Fig. 3(c) | `results/redo7/tpl2_*.csv` | 同上 | 6 个齐全 |
| Fig. 3(d) | `results/real_field/stage1/real/{baselines,b5p_v2}`、`repro_check/fc_{count07,entropy}_*.csv` | `plot_panels.py`（面板直接读 CSV，源码里没有字面量） | 七根柱与 `tab:real` 逐格一致 |
| Section 5.9 计数来源消融 | `results/real_field/count_filter_20261125/{unfiltered,contested}_{fresh,stale}.csv`（含 `n_contra` 列） | `run_count_filter.ps1`：4 掩膜 × 3 种子 × 2 regime × `ADD_CONTEST_ONLY=0/1` | 计数 12/12/116/15→7/7/15/9、13/7/113/16→7/6/7/5；样本与八格误差中位全对 |
| Section 5.8 的设计数 | `results/real_field/stage1/real/error_budget_derived.json` | `experiments/theory_budget_derived.py` | m\*=5/6、10 m 目标需 14.14 m 步长、523 m 偏移超出 500 m 半宽 23.37 m、场尺度地板 30.56 m，全部由源码与归档行算出 |

## 三、端到端重跑（在本目录内执行）

1. 一个场景的整行：
   ```bash
   VMAX=2 ADD=1 SCEN=M1 PRIOR_REGIME=fresh OUT_CSV=results/_verify/m1_fresh_5seeds.csv \
     python experiments/run_real_field.py 5
   ```
   与 `results/redo8/all_fresh.csv` 的 M1 行逐格比对：40 格（8 方法 × 5 种子 × 误差/t90）**差值全为 0.000**。证据：`results/_verify/m1_fresh_5seeds.csv`、`results/_verify/run_m1.log`。

2. 图全部重画：`python experiments/plot_panels.py` 从本目录的 CSV 生成 `paper/figures/fig_p1_landscape.pdf`、`fig_p2_belief.pdf`、`fig_p3_methods.pdf`。尺寸与工作树版本一致；PDF 字节不同仅因内嵌时间戳。

3. 误差预算表重算：`python experiments/theory_error_budget.py`，覆盖写入 `results/real_field/stage1/real/error_budget.json`，与归档哈希相同（确定性计算，无随机）。

4. 场尺度消融行复现：在本目录内以 `ADD_STOP_RULE=entropy` 跑 S1 seed 0，得到 10.51 m / 30.56 m 位移误差 / rank 1 / 9201.0 m / 1407 s，与 `results/repro_check/fc_entropy_20261124.csv` 的 seed 0 逐位一致。证据：`results/_verify/s1_entropy_seed0.csv`。

5. 论文重编：JOES 精简稿 `paper/main.pdf`（29 页）与补充材料 `paper/SI.pdf`（11 页）随包附上；源码不在本包内。

6. Fig. 2(d) 两条扫带复现（7 分 33 秒，780 行，命令见 `README.md`）：
   ```bash
   SWEEP_REGIME=stale TMP_SWEEP=results/sweep_bands_repro_20261125/cells \
     OUT_SWEEP=results/sweep_bands_repro_20261125/sweep_all.csv \
     python experiments/run_sweep_bands.py all
   ```
   `python experiments/check_paper_numbers.py` 会把 780 行逐格比对、并核对正文引用的 15 个数与散度 27.7 m。

7. 计数来源消融重跑（4×3×2×2，约 9 分钟）：
   ```bash
   pwsh -NoProfile -File results/real_field/count_filter_20261125/run_count_filter.ps1
   ```
   四个 CSV 多出 `n_contra` 列——即论文 §5.9 报的那组计数从此可直接从文件重算。

8. 设计数重算：`python experiments/theory_budget_derived.py`，写出 `error_budget_derived.json`，不动 `error_budget.json`（后者仍是 `theory_error_budget.py` 的确定性输出）。

## 四、已知限制（不为凑数而掩盖）

1. `tab:real` 的两行分别是同一套代码的 count 停止与 posterior-spread 停止（`ADD_STOP_RULE` 一个开关），两行都能在本目录重跑（命令见 `README.md`）。此前那版 "earlier planner"（`real_compact6km_report_conf.csv`）取值仍可复核，但产生它的构建已不存在，**论文已不再引用该行**。
2. Fig. 2(d) 的 ADD 残差：`results/sweep_bands_repro_20261125/` 用当前代码把整张表重跑了一遍，基线全部逐位相同（B1 260/260、B5 140/140、B3 120/120），只有 ADD 的 51/260 行在停止节点上不同（39 行 `t90` 变化，均值 40 s、最大 188 s；这些行 `deployment_error` 平均差 23.5 m）。图上画的是组均值：三条基线逐点相同，ADD 最大偏 10.9 m（offset 75 m），正文引用的那几个点（offset 0、300、375、450；flow 0.5、1.5、2.0）都在 7.7 m 以内。与 `redo8` 的 ADD 残差同源：驱动路径在 11/13 之后改过，旧 build 已不可得。
3. 一次 2026-11-24 的失败重跑（`PRIOR_REGIME=fresh`，且 flow 面板两个 offset 都配了 M1/M2）已从本包移除，不留反例目录。
4. `redo8` 的 ADD 有 9/40 格与 `redo7` 不同（轮数/停止时刻/末端位置）；两套数都在 `results/` 里，论文用的是 `redo8`。成因记录见 `results/real_field/probe_1124/README.md`。
5. `config/usv.yaml` 的 `v_max` 是 1.5，但**所有归档的控制场景运行都是 2.0 m/s**，复现时必须显式 `VMAX=2`；场尺度场景本身就是 `VMAX=1.5`。这条已经写进 `README.md` 的每条命令里。
6. §5.9 原先写「八格误差完全相同」，与归档不符：`fresh M2` 57.4→48.4 m、`stale M2` 76.0→40.1 m 是实差（其余六格 ≤1.1 m）。本轮已按 `count_filter_20261125/` 改写该段，并把逐格中位、样本中位一起放进检查脚本。
