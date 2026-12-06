# {{COMPETITION_NAME}} (`{{COMPETITION_SLUG}}`) 最终研究结项报告

- 协议：`KAL-V2.0`，全阶段沿用同一套冻结 CV 划分，未重新切分。

## 0. 结论摘要

1. **主选模型**：`weighted_raw`（SLSQP 非负加权融合），OOF 主指标 = `—`（相对 S0 锚点 `—`）。
2. **统计显著性**：2,000 次分层配对 Bootstrap 95% CI = `[—, —]`，单侧 p = `—`。
3. **分折一致性**：`—/5` 折正提升。
4. **S1/S2 特征结论**：保留特征 `—`（其余特征未通过阴性对照或 `stable_if` 判据）。
5. **最终提交**：通过全部 5 道终审关卡，MD5 = `—`。

## 1. V2-S0：协议冻结与基线锚点

- 原始数据 SHA-256 校验通过。
- 基线 OOF 主指标 / Brier / LogLoss 与 95% Bootstrap CI：见 `cache/s0_metrics.json`。

## 2. V2-S1 / V2-S2：特征消融与阴性对照

- 阴性对照（行内打乱噪声基准）ΔAUC 区间：`—`。
- 候选特征消融结果与保留决策：见 `cache/s2_ablation.json`。

## 3. V2-S3：异构模型族融合与概率校准

- 异构模型族（LightGBM / CatBoost / XGBoost / LogisticRegression / MLP）单模表现与 SLSQP 权重：见 `cache/s3_summary.json`。
- 校准对比（Raw vs Platt vs Isotonic）：见 `cache/s3_summary.json`。

## 4. V2-S4：统计显著性与 5 道终审关卡

- 5 道终审关卡全部通过：见 `cache/s4_summary.json`。
