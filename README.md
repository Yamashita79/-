# 论文复现评估版仓库（MSML-TL）

## Project Overview

本仓库用于复现论文 A multi-source multi-layer-based transfer learning approach for forecasting customer demands of newly launched products，并提供统一的数据处理、训练、实验矩阵、结果汇总与可视化能力。

当前仓库已经实现并整合以下方法：

1. No-TL
2. SS-TL
3. MSWA-TL
4. MSSB-TL
5. MSML-TL
6. MSML-TL-RFE

核心输出指标为 RMSE、Accuracy 与 prediction_shape。

## Repository Status

当前仓库状态为可运行、可验证、可批量评估：

1. 三数据集的数据清洗与预处理链路均已实跑通过。
2. 三数据集最小训练检查均已实跑通过并输出 RMSE、Accuracy、prediction_shape。
3. paper alignment smoke test 已实跑，16 个组合全部成功。
4. 完整论文实验矩阵（含 No-TL）已实跑完成并输出结果文件与可视化报告。
5. No-TL 基线模块与统计显著性分析模块已接入，No-TL 已完成最小实跑校验。

## Implemented Methods

本仓库当前统一评估管线中包含以下方法：

1. No-TL：仅 target domain 训练的无迁移基线
2. SS-TL：单源迁移学习基线
3. MSWA-TL：多源加权聚合
4. MSSB-TL：多源分阶段迁移
5. MSML-TL：多源多层迁移主方法
6. MSML-TL-RFE：在 MSML-TL 上叠加 RFE 特征筛选

注：启动器统一报告中展示名 MSADW-TL 对应项目内部实现 MSML-TL（仅展示别名，不改动算法逻辑）。

## Baseline Model

当前已补齐论文关键基线 No-TL（No Transfer Learning）：

1. No-TL 仅使用 target domain 数据训练 CNN。
2. 不使用任何 source domain 数据与迁移参数。
3. CNN backbone 与 SS-TL 对齐，避免因网络结构差异造成不公平对比。

实现位置：

1. [src/models/no_tl_model.py](src/models/no_tl_model.py)
2. [src/experiment/run_no_tl_experiment.py](src/experiment/run_no_tl_experiment.py)

## Statistical Analysis

当前已补齐统计显著性分析模块：

1. Friedman Test
2. Wilcoxon Signed Rank Test（MSML-TL-RFE 对比 No-TL/SS-TL/MSWA-TL/MSSB-TL/MSML-TL）
3. Method Average Rank

用途：用于判断 MSML-TL-RFE 是否相对对照方法具有统计显著优势。

实现位置：

1. [src/analysis/statistical_tests.py](src/analysis/statistical_tests.py)
2. [scripts/run_statistical_analysis.py](scripts/run_statistical_analysis.py)

## Supported Datasets

当前仓库支持并已接入以下数据集：

1. Dataset1
2. Dataset2
3. Dataset3

数据路径定义在 [configs/dataset_paths.json](configs/dataset_paths.json)。

数据字段标准化后至少包含：

1. date
2. entity_id
3. item_id
4. sales

数据说明见 [data/README_data.md](data/README_data.md)。

## Data Processing Pipeline

三数据集统一采用以下处理链路（已验证可运行）：

1. load_dataset
2. extract_datetime_features
3. build_source_target_split
4. temporal_split_by_ratio_or_dates
5. normalize_features
6. build_tabular_sequence

对应检查脚本为 [scripts/check_all_dataset_pipelines.py](scripts/check_all_dataset_pipelines.py)。

## Training & Evaluation Pipeline

训练与评估流程概览：

1. 按 dataset 与方法准备 source/target 数据
2. 执行方法训练：No-TL / SS-TL / MSWA-TL / MSSB-TL / MSML-TL / MSML-TL-RFE
3. 在目标域评估 RMSE 与 Accuracy
4. 汇总 prediction_shape 与元信息
5. 执行统计显著性检验（Friedman + Wilcoxon + Average Rank）

完整实验入口：

1. [scripts/run_full_paper_experiments.py](scripts/run_full_paper_experiments.py)
2. [scripts/run_full_experiment_matrix.py](scripts/run_full_experiment_matrix.py)

最小训练检查入口：

1. [scripts/check_all_dataset_min_train.py](scripts/check_all_dataset_min_train.py)

## Paper Alignment Coverage

当前论文对齐覆盖范围（已接入代码和实验配置）：

1. 信息共享场景：
	1. without_information_sharing
	2. with_information_sharing
2. source_count 敏感性：
	1. k=1
	2. k=3
	3. k=6
	4. k=9
3. 评估口径：
	1. 默认 evaluation_scale = normalized

paper alignment smoke test 覆盖 16 组合：

1. 2 methods
2. 4 source counts
3. 2 information sharing modes

对应脚本与结果：

1. [scripts/run_paper_alignment_smoke_test.py](scripts/run_paper_alignment_smoke_test.py)
2. [outputs/paper_alignment_smoke_test/dataset1_alignment_smoke_results.csv](outputs/paper_alignment_smoke_test/dataset1_alignment_smoke_results.csv)

## Verified Runtime Checks

以下检查已在当前仓库实跑通过：

1. 三数据集数据管道检查：3/3 成功
	1. 结果见 [outputs/pipeline_checks/all_dataset_pipeline_check.csv](outputs/pipeline_checks/all_dataset_pipeline_check.csv)
2. 三数据集最小训练检查：3/3 成功
	1. 结果见 [outputs/pipeline_checks/all_dataset_min_train_check.csv](outputs/pipeline_checks/all_dataset_min_train_check.csv)
3. paper alignment smoke test：16/16 成功
	1. 结果见 [outputs/paper_alignment_smoke_test/dataset1_alignment_smoke_results.csv](outputs/paper_alignment_smoke_test/dataset1_alignment_smoke_results.csv)
4. 完整论文实验矩阵：已成功完成，当前结果文件共 102 行，失败 0 行
	1. 结果见 [outputs/experiment_results/full_paper_results.csv](outputs/experiment_results/full_paper_results.csv)
5. No-TL 接入校验：已通过最小实跑（统一入口 enabled_methods=['No-TL']）
6. 统计分析脚本：已成功生成 Friedman/Wilcoxon/平均排名报告
	1. 结果见 [outputs/statistical_reports](outputs/statistical_reports)

## How to Run

推荐解释器路径（当前已验证可训练）：

/Users/ming/.pyenv/versions/3.9.6/bin/python

一键启动（macOS 双击或命令行执行）：

./run_benchmark.command

分步命令（均为真实可用命令）：

1. 环境检查
	/Users/ming/.pyenv/versions/3.9.6/bin/python scripts/check_runtime_environment.py
2. 三数据集数据管道检查
	/Users/ming/.pyenv/versions/3.9.6/bin/python scripts/check_all_dataset_pipelines.py
3. 三数据集最小训练检查
	/Users/ming/.pyenv/versions/3.9.6/bin/python scripts/check_all_dataset_min_train.py
4. paper alignment smoke test
	/Users/ming/.pyenv/versions/3.9.6/bin/python scripts/run_paper_alignment_smoke_test.py
5. 完整实验运行
	/Users/ming/.pyenv/versions/3.9.6/bin/python scripts/run_full_paper_experiments.py
6. 结果可视化与报告
	/Users/ming/.pyenv/versions/3.9.6/bin/python scripts/generate_results_report.py
7. 统计显著性分析
	/Users/ming/.pyenv/versions/3.9.6/bin/python scripts/run_statistical_analysis.py

## Outputs

核心输出目录：

1. [outputs/experiment_results](outputs/experiment_results)
2. [outputs/results_reports](outputs/results_reports)
3. [outputs/pipeline_checks](outputs/pipeline_checks)
4. [outputs/paper_alignment_smoke_test](outputs/paper_alignment_smoke_test)
5. [outputs/statistical_reports](outputs/statistical_reports)

重点结果文件：

1. [outputs/experiment_results/full_paper_results.csv](outputs/experiment_results/full_paper_results.csv)
2. [outputs/results_reports/full_paper_results_formatted.csv](outputs/results_reports/full_paper_results_formatted.csv)
3. [outputs/results_reports/full_paper_rmse_bar.png](outputs/results_reports/full_paper_rmse_bar.png)
4. [outputs/results_reports/full_paper_accuracy_bar.png](outputs/results_reports/full_paper_accuracy_bar.png)
5. [outputs/experiment_results/full_paper_dataset_method_summary.csv](outputs/experiment_results/full_paper_dataset_method_summary.csv)
6. [outputs/experiment_results/full_paper_best_per_dataset.csv](outputs/experiment_results/full_paper_best_per_dataset.csv)
7. [outputs/experiment_results/full_paper_global_best.csv](outputs/experiment_results/full_paper_global_best.csv)
8. [outputs/statistical_reports/friedman_test_results.csv](outputs/statistical_reports/friedman_test_results.csv)
9. [outputs/statistical_reports/wilcoxon_pairwise_results.csv](outputs/statistical_reports/wilcoxon_pairwise_results.csv)
10. [outputs/statistical_reports/method_average_ranks.csv](outputs/statistical_reports/method_average_ranks.csv)
11. [outputs/statistical_reports/method_average_rank_bar.png](outputs/statistical_reports/method_average_rank_bar.png)
12. [outputs/statistical_reports/wilcoxon_significance_table.csv](outputs/statistical_reports/wilcoxon_significance_table.csv)

## Known Warnings / Known Gaps

当前已知但不阻塞运行的问题：

1. Dataset2 可能出现 pandas DtypeWarning（StateHoliday 混合类型）
	1. 当前不阻塞实验运行
2. TensorFlow 可能出现 retracing warning
	1. 当前不阻塞实验运行
3. 与论文表格中的绝对 RMSE 数值仍可能存在偏差
	1. 可能来源于评估口径、随机种子、训练轮数、窗口定义等差异
4. 统计检验结果会随实验随机性波动（随机种子、训练轮数、窗口定义等），建议在固定种子下多次复核

## Recommended Python Environment

当前已确认可正常导入 TensorFlow 并运行训练的解释器为：

/Users/ming/.pyenv/versions/3.9.6/bin/python

环境建议：

1. 优先使用同一 pyenv 解释器贯穿检查、训练与汇总。
2. 若仓库内存在 .venv 或 .venv311，请避免与 pyenv 环境混用，防止解释器错位与依赖误判。

## Current Reproduction Status

1. Code integration: completed
2. 3-dataset preprocessing: verified
3. 3-dataset minimal training: verified
4. paper alignment scenarios: fully verified
5. full paper-scale benchmarking: completed (latest full run includes No-TL)
6. No-TL baseline integration: completed (sanity run verified)
7. statistical significance module: completed (report generation verified)

## Repository Structure

建议重点关注以下目录：

1. src
2. scripts
3. tests
4. outputs
5. configs
6. data

详细结构见 [REPOSITORY_STRUCTURE.md](REPOSITORY_STRUCTURE.md)。
