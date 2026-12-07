# KAL-Starter-V2 — 标准化 Kaggle 表格竞赛脚手架

> **A standardized, leakage-free Kaggle tabular competition starter framework.** Built from the **KAL V2.0** multi-agent workflow, featuring one-command project scaffolding, SHA-256 protocol freezing, out-of-fold preprocessing, negative-control feature ablation, SLSQP non-negative heterogeneous ensembling, and G1–G5 submission gates.

基于 **KAL V2.0** 实战闭环沉淀的通用 Kaggle 表格竞赛脚手架，支持一键初始化新赛题、协议冻结、折内防泄露预处理、阴性对照特征消融、异构模型族 SLSQP 非负融合与五道提交终审关卡。

---

## 1. 项目定位与实战基准（KAL V2.0 验证）

本脚手架抽离自 `playground-series-s6e12` 实战闭环：
- **端到端耗时与算力**：全流程约 **3 小时**（脚本累计壁钟 ~24.6 分钟），全程在本地单卡（RTX 4060 8GB）+ 16 核 CPU 执行，**云端 0 CU / \$0**。
- **实战成绩**：OOF ROC-AUC **`0.836148`**（较 S0 基线 `+0.001395`，2,000 次分层配对 Bootstrap $p < 0.0005$），Public LB **`0.83740`**。

---

## 2. 仓库目录结构

```text
KAL-Starter-V2/
├── README.md                          # 标准化参赛 SOP（本手册）
├── LICENSE                            # MIT 开源许可证
├── .env.example                       # 环境变量与路径配置模板（脱敏）
├── .gitignore                         # 敏感凭据、数据集与模型权重忽略规则
├── requirements-lock.txt              # 核心依赖版本锁定
├── new_competition.py                 # 新比赛一键初始化脚本
├── configs/
│   └── competition_template.yaml      # 比赛元配置模板（唯一需按新赛题修改的文件）
├── templates/
│   ├── cost_ledger_template.md        # 全阶段耗时与算力成本对账模板
│   └── final_report_template.md       # 结项报告标准结构模板
└── src/
    ├── __init__.py
    ├── utils_io.py                    # 数据读取、SHA-256 校验、CV 划分、折叠对齐硬校验、Bootstrap
    ├── s0_baseline.py                 # S0：协议冻结 + 折内预处理 + LightGBM 锚点 + Bootstrap CI
    ├── s2_ablation.py                 # S2：特征消融 + 行内打乱纯噪声阴性对照 + 保留判据
    ├── s3_ensemble_calibration.py     # S3：异构模型族训练 + SLSQP 非负加权 + 校准对比
    └── s4_significance_finalize.py    # S4：2,000 次分层配对 Bootstrap + G1–G5 提交终审关卡
```

---

## 3. 开新赛标准五步快速上手（Quickstart SOP）

1. **安装依赖并一键初始化新赛项目**：
   ```bash
   pip install -r requirements-lock.txt
   python new_competition.py --dir /path/to/workspace/<comp_slug> --slug <comp_slug> --name "<Competition Name>" --id-col id --target-col target
   ```
2. **环境与配置文件准备**：
   - 如需使用 Kaggle CLI 下载数据，可复制 `.env.example` 为 `.env` 并填入个人凭据（切勿提交真实 `.env` 或 `kaggle.json`）。
   - 编辑 `/path/to/workspace/<comp_slug>/configs/<comp_slug>.yaml`，填写数据路径、Metric、`id_column` / `target_column`、CV 策略，并将 `paths.cache_dir` 指向独立缓存目录（如 `/path/to/cache/<comp_slug>`）。
3. **运行 S0 冻结协议与基线锚点**：
   ```bash
   python -m src.s0_baseline --config configs/<comp_slug>.yaml
   ```
4. **完成 S1 零算力特征推导并运行 S2 严格消融 + 阴性对照**：
   ```bash
   python -m src.s2_ablation --config configs/<comp_slug>.yaml [--features-module src.my_features]
   ```
5. **运行 S3 异构融合与校准诊断 → S4 显著性检验与终审提交**：
   ```bash
   python -m src.s3_ensemble_calibration --config configs/<comp_slug>.yaml
   python -m src.s4_significance_finalize --config configs/<comp_slug>.yaml
   ```

---

## 4. S0 → S4 阶段验收红线与防泄露契约

- **S0（协议冻结与基线锚点）**：
  - 原始数据支持 SHA-256 锁定校验；
  - 严格执行折内 `fit` 预处理（类别 `OrdinalEncoder` + 数值训练折中位数填充）；
  - `verify_fold_alignment` 强制校验 OOF 样本顺序、主键与 `fold_id` 对齐。
- **S1（零算力特征推导）**：
  - 0 训练 / 0 GPU 纯文本特征推导，明确每个特征的折内防泄露契约。
- **S2（特征消融与阴性对照）**：
  - 自动运行行内随机打乱纯噪声阴性对照，建立噪声基准区间；
  - 保留特征硬判据：$\Delta\text{OOF} > 0$、改善折数 $\ge \lceil 0.8K \rceil$（5 折中至少 4 折）、配对 Bootstrap CI95 下界 $> 0$。
- **S3（异构融合与校准诊断）**：
  - 覆盖异构模型族（LightGBM / CatBoost / XGBoost / LogisticRegression / MLP）；
  - 使用折内 **SLSQP 非负加权**（禁用无脑等权平均），并对比 Raw / Platt / Isotonic 概率校准效果。
- **S4（显著性检验与 G1–G5 提交终审）**：
  - `B=2000` 分层配对 Bootstrap 显著性检验（要求 `CI95 Lower > 0` 且单侧 $p < 0.05$）；
  - **G1–G5 五道提交终审关卡**：文件非空（G1）、行列与 Schema 匹配 `sample_submission.csv`（G2）、主键严格对齐（G3）、无 NaN/Inf（G4）、概率值域严格位于 `[0, 1]`（G5）。

---

## 5. 工程与多 Agent 协作纪律

- **目录隔离规范**：中间产物、缓存 OOF、测试日志统一写入独立缓存目录（如 `/path/to/cache/<comp_slug>/`），备份统一写入独立备份目录；项目主目录仅保留干净代码与定稿报告。
- **零付费云端 API 禁令**：全流程仅使用本地 Python 环境与本地 CPU/GPU，严禁调用外部付费云端 API（0 CU / 0 次调用）。
- **新赛启动握手三要素**：启动新赛前需明确（1）比赛 Slug 与主指标、（2）数据字段与防泄露切折依据、（3）执行层与缓存/项目路径。
