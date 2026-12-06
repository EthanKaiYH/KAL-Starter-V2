# KAL-Starter-V2: 标准化 Kaggle 竞赛脚手架

基于 `KAL-V2.0` 实战闭环沉淀的通用表格竞赛脚手架，支持一键初始化新比赛、协议冻结、折内防泄露预处理、阴性对照特征消融、异构模型族 SLSQP 非负融合与 5 道终审关卡。

## 一键初始化新比赛

```powershell
python new_competition.py --dir F:\code\my-new-comp --slug my-new-comp --name "My New Comp" --id-col id --target-col target
```

## 标准化参赛 SOP（S0 → S4）

1. **修改配置**：仅需编辑 `configs/<slug>.yaml` 中的数据路径、列名与模型参数。
2. **S0 基线冻结**：
   ```powershell
   python -m src.s0_baseline --config configs/<slug>.yaml
   ```
   - 验收红线：生成 `oof_preds/oof_s0_baseline.parquet`、`reports/reliability_s0.png` 与 2000 次分层 Bootstrap CI。
3. **S2 特征消融与阴性对照**：
   ```powershell
   python -m src.s2_ablation --config configs/<slug>.yaml [--features-module src.my_features]
   ```
   - 验收红线：必须跑通纯噪声阴性对照；仅当候选特征同时满足 `oof_delta_gt`、`min_folds_improved` 与 `paired_ci95_lower_gt` 时才保留。
4. **S3 异构融合与校准**：
   ```powershell
   python -m src.s3_ensemble_calibration --config configs/<slug>.yaml
   ```
   - 验收红线：严禁无脑等权平均，必须对比 `simple_mean` 与 `SLSQP` 非负加权，并检验 Raw / Platt / Isotonic 校准效果。
5. **S4 显著性检验与 5 道终审关卡**：
   ```powershell
   python -m src.s4_significance_finalize --config configs/<slug>.yaml
   ```
   - 验收红线：2000 次分层配对 Bootstrap 显著，且最终提交通过全部 5 道关卡（非空、行列匹配、ID 对齐、无 NaN/Inf、概率在 `[0, 1]`）。
