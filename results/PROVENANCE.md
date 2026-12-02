# 结果溯源索引（results/）

最后更新：2026-11-24。本文件回答一个问题：**每个结果目录里的数，能不能从现存代码重跑出来。**

项目此前没有版本控制，多处实验由临时脚本驱动、环境变量没有记录，因此下表"可复现"一列是按"有驱动脚本 + 有配方 + 代码还在 + 已实测"判定的，不含猜测。

| 目录 | 内容 | 生产入口 | 配方是否记录 | 本次实测 | 结论 |
|---|---|---|---|---|---|
| `redo8/all_{fresh,stale}.csv` | **论文 Table 4/5 现用它**（2026-11-24 重跑并切换） | `run_real_field.py` | release README 有命令（`VMAX=2 SCEN=M1,M2,M3,M4 PRIOR_REGIME=$reg ADD=1 … 5`） | 基线 5 个逐位相同；ADD 31/40 单元相同，偏差与 `probe_1124` 一致 | **可现跑** |
| `redo7/acq/`, `redo7/mesh/`, `redo7/tpl2_*`, `redo7/fc_*`, `redo7/b4_*.csv` | 模板退化、网格、采集准则与场尺度消融归档 | `run_real_field.py` | README 完整 | 随主表核对 | **论文引用源，保留** |
| `sweep_all.csv` + `sweep_bands_repro_20261125/sweep_all.csv` | Fig. 2(d) 两条扫带 | 原本无驱动；现为 `experiments/run_sweep_bands.py` | 脚本 docstring 记反推的设计 | 单格实测：ADD/B1 逐位相同，B3 在缩放流场下不同（305.0 vs 332.3） | **部分可复现**（B3 带沿用归档） |
| `real_field/alt_matrix_20261124/` | 替代方案矩阵（Table 3/6） | 同上，`MATRIX=1 SWEEP=1` | README 完整（含弃用变体） | M1 calm 整格重跑：4 方法 × 3 种子 × 5 个指标，差值全为 0.000 | **可复现（逐位）** |
| `real_field/count_filter_20261125/` | 计数来源过滤消融 | 同上，`ADD_CONTEST_ONLY=1/0` | 目录内 `run_count_filter.ps1` | 未重跑 | 配方齐备，预期可复现 |
| `repro_check/` | 场尺度归档 vs 当前快照 | 同上，`SCALE_RUN=1 …` | NOTES 完整（含逐种子表） | 归档值本就不可达，已如实记录 | **差异已记录**（归档 build 不存在） |
| `repro_check/fc_entropy_20261124.csv` | `tab:real` posterior-spread 行（同代码单开关消融，10 种子，2026-11-24） | `run_real_field.py` + `ADD_STOP_RULE=entropy` | `manifest_repro_check.json` + 代码快照 | 中位 12.2 / 均值 31.1 / 最大 101.5 m，节点 8/10 | **可复现** |
| `fig2/trace_v2/` | 图 2(d) 轨迹（2026-11-24） | `experiments/run_fig2_traces.py` | 脚本 + `manifest_fig2_traces.json` + `code_snapshot_fig2_traces.zip` | 8 次任务中 7 次与 redo7 同种子逐位相同 | **可复现（逐位）** |
| `real_field/verify_1124/`, `verify_1127/`, `_verify/`, `real_field/probe_1124/` | 复现性抽查、模型一致性审计与残差排查证据 | `run_real_field.py` | 各目录内 README | — | 证据文件，留档 |

## 局部差异（redo7）

排查记录见 `real_field/probe_1124/README.md`，结论：

- `ADD_DEDUP=0.3` 不是原因：它改变后验，M3 fresh s0 的位移误差由 134.63 m 变 145.77 m、落点从 `(-250,125)` 变 `(-125,125)`。
- `ADD_CONTEST_ONLY=1` 不是原因（方向相反）：该口径下 fresh 12/20、stale 13/20 单元偏离归档，而当前默认口径（不过滤，与 `add_slick.py` 注释一致）是 fresh 5/20、stale 4/20。
- `ADD_DEPLOY=mean`、`ADD_FLAT_GUARD=1` 对三个不合单元逐位无影响。
- 残差 9/40 另有来源（轮数既向上也向下：M2 stale s4 6→9、M1 stale s0 10→3），归档 build 已不在仓库，无法继续定位到具体一行。
- 制度级后果：fresh 轮次均值 3.20（同归档）、t90 375→367 s；stale 轮次 6.80→6.35、t90 607→597 s、误差均值 70.1→69.5。逐掩膜中位误差 38/40 一致。论文引用的是归档值。

## 2026-11-24 起的新规矩

1. 项目已是 git 仓库，首个提交 `558b64c`（972 个文件，`data/` 大文件除外）。
2. 每次实验结束，`run_real_field.py` 与 `run_fig2_traces.py` 会在输出目录写 `manifest_<name>.json`：时间、命令、相关环境变量、`src/`+`experiments/`+`config/` 的逐文件 SHA-256、所读掩膜数据的 SHA-256、Python/包版本，并附 `code_snapshot_<name>.zip`。
3. 受控场景一律显式写 `VMAX=2`（config 默认 1.5 不对应任何已归档运行，这是本次一度误判"结果不可复现"的直接原因）。
4. `src/utils/provenance.py::compare_manifests` 可对比两次运行的代码/数据/环境差异。
5. 每个表/图的数据文件与驱动脚本对照见 `results/SAVED_AUDIT_20261124.md`；新增 `experiments/run_sweep_bands.py` 补上 Fig. 2(d) 缺失的驱动。

## 非权威批次（留档，论文不引用）

| 目录 | 状态 |
|---|---|
| `redo7/all_*.csv` | 被 `redo8/all_*.csv` 取代（Table 4/5 用 redo8），保留为 `probe_1124/` 与 `repro_check/NOTES.md` 的审计对照；`redo7/acq/`、`redo7/mesh/`、`redo7/tpl2_*`、`redo7/fc_*` 仍是论文引用源 |
| `real_field/stage1/real/real_compact6km_report_conf.csv` | 早期 planner 的 10 种子行，产生它的 build 已不存在，论文不引用 |

论文每张表、每张图对应的权威文件见根 `README.md` §5；本包 `paper/` 只放编译好的 `main.pdf`、`SI.pdf` 与三张图 PDF，不含 LaTeX 源码或旧稿。
