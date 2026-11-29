# opus085 候选 C3：净新增数据与成对复判（CRJ）

C3 在 C1（完整 V31，q8v5 换成 q8pool）之上做两件可分开评估、可关闭的事：

1. **数据**：审计 Open Pool v19 之外的公开来源，只把逐条过关的净新增行并入池，按 A1 同一配方重训成员（D1）。是否重训由预先登记的门槛决定。
2. **方法**：成对混淆复判器 CRJ。只在官方折内验证通过的“类别 a → 类别 b”方向上改判，证据来自只用公开池训练、从未见过官方文本的第一阶段成员 S1。

本文件是设计和运行手册；交接与证据见 [opus085 交接](worklog/opus085-handoff.md)，委托原文见 [opus085 委托](specs/opus085-brief.md)。实现由代理完成，不是用户本人的实验成果。

## 预先登记

参数和门槛写在 [configs/crj_v1.toml](../configs/crj_v1.toml)，来源与文件哈希写在 [configs/crj_sources_v1.json](../configs/crj_sources_v1.json)。A1 的配置、来源锁、门槛和成员包都不改。

| 项目 | 规则 |
|---|---|
| 折 | A1 的 prompt_id 五折，摘要 `ff3453131989daf2379816eef5ed02086ec0a6488e20815d0bd2ef35c1c40193` |
| CRJ 方向注册 | 训练折里 base 的 top-2 恰为 (a, b) 且真值为 b 的行 ≥ 8；S1 在真值 ∈ {a, b} 的行上对 b 的成对精确率 Wilson 95% 下界 ≥ 0.80；在 base 决策上净改对 ≥ 3。阈值网格 0–4 log 单位，取最小可行值 |
| CRJ 排除 | GLM 家族整体排除，由 V31 的 GLM 似然阶段负责；改判后的类别必须满足 V31 最终排版不变式；被 GLM 阶段判成 GLM 的行受保护 |
| 全局上限 | 单次运行改判超过 3% 的行时整体停用，退回原预测 |
| CRJ 门槛 | 嵌套五折净改对 ≥ 5、BA 差 > 0、按 prompt 自助抽样 Δ>0 比例 ≥ 0.90，且全量拟合至少注册一个方向 |
| D1 数据门槛 | A1 S2 召回 < 0.50 的类别合计净新增 ≥ 1,000 行时才重训 |
| D1 成员门槛 | D1M0 − D0M0 ≥ +0.005 且 Δ>0 比例 ≥ 0.90 时才换用 D1 成员 |
| 决定 | 成员取 D0 且 CRJ 未过门槛时撤回（C3 等同 C1，不提交）；否则 C1 出分后再考虑提交 |

## 四个对比臂

全部在 2,699 条官方行、同一折映射上计算。S1 从未见过官方文本，S2/C0 是折外预测，因此四臂在所有官方行上都可公正比较。V31 其他成员见过官方行，没有可信折外输出，V31 层面的增益只能看公榜。

| 臂 | 数据 | 方法 |
|---|---|---|
| D0M0 | A1 锁定池 | A1 的 S2 五折 OOF（C1 成员） |
| D1M0 | 锁定池 + 净新增 | 同配方重训的 S2' |
| D0M1 | 锁定池 | S2 + CRJ（证据 S1） |
| D1M1 | 锁定池 + 净新增 | S2' + CRJ（证据 S1'） |

另报两个诊断臂：S1 单独、S1/S2 对数概率平均。它们不参与决定。

## 服务器运行

前提：A1 运行目录 `artifacts/member-q8pool-v1` 已完成；GPU 环境与 A1 相同；有网络（匿名公开下载，不读凭据）。

```bash
cd ~/kaggle-name-that-llm-lhb/Kaggle-Name-That-LLM && (
  set -e
  commit='<复审通过并推送的 40 位 SHA>'
  git cat-file -e "$commit^{commit}" 2>/dev/null || git -c http.version=HTTP/1.1 fetch origin
  git switch --detach "$commit"
  bash scripts/run_crj_server.sh --commit "$commit" --python ../.venv-gpu-check/bin/python \
    --run-root artifacts/opus085-crj-v1 --a1-root artifacts/member-q8pool-v1
)
```

续跑在同一命令后加 `--resume`；只看阶段计划加 `--dry-run`。每个阶段写 `attempt-N/{started,completed|failed}.json`、`stage.log`、`resources.json`，GPU 阶段另有 `gpu_samples.csv`。阶段 04 从最近完整检查点续训，阶段 05 复用已完成的折。

| 阶段 | 内容 | 估时（未实测） |
|---|---|---|
| 00 preflight | 校验 A1 运行的 commit、配置和各阶段摘要，官方 train、折、V31 源码 | 1–3 分钟 |
| 01 probe | S1 在合成锚点上的 fp16/bf16 读出（子进程）与 V31 `infer.py` 对齐、显存峰值、吞吐 | 5–10 分钟 |
| 02 sources | 匿名重放来源锁中的文件并校验字节数与 SHA-256 | 2–5 分钟 |
| 03 data | 审计；净新增表必须与已提交的 `reports/opus085-data-audit/net_new.json` 完全一致；D1 池与门槛 | 5–15 分钟 |
| 04 d1_stage1 | D1 样本上的第一阶段（门槛不过则跳过） | 约 4.5–5 小时 |
| 05 d1_stage2 | S1' 读出，五折加全量第二阶段 | 约 1.3–1.5 小时 |
| 06 evaluate | 四臂、嵌套 CRJ、配对自助抽样、预登记决定 | 5–15 分钟 |
| 07 package | S1 导出、第 0 折对齐、锚点、规则、MANIFEST；D1 成员时另打包六个适配器 | 15–40 分钟 |
| 08 report | 白名单公开报告 `reports/opus085-crj-v1/` | 1 分钟 |

## Kaggle 交接

上传前核对目标账号和 Private 可见性。C3 Notebook 由 [scripts/build_crj_notebook.py](../scripts/build_crj_notebook.py) 从固定 V31 源码生成：先套用 C1 补丁且逐格不变，再插入三格。`crj-asset` 校验 CRJ 包，`crj-readout` 在 comp_stack 之前用固定 `infer.py` 读出 S1，`crj-apply` 在 V31 最终后处理之后改判。任何读出或对齐失败都保留 C1 的 `submission.parquet`。把 `crj-asset` 里的 `CRJ_ENABLED` 设为 `False` 即可整体关闭。

```bash
PYTHONPATH=src .venv/bin/python scripts/build_crj_notebook.py \
  --source artifacts/v31-asset-cache/v31_372363760.json \
  --member-manifest reports/member-q8pool-v1/package_manifest.json --member-version 1 \
  --crj-manifest reports/opus085-crj-v1/package_manifest.json --crj-version "$CRJ_VERSION"
```

阶段 06 选中 D1 成员时，把 `--member-manifest`、`--member-dataset` 换成 D1 包（`huabi1024/ntl-q8pool-member-d1`）。若 D1 入选而 CRJ 未过门槛，直接用 `scripts/build_v31_member_notebook.py` 生成只换成员的 Notebook，不插入 CRJ 格。

S1 读出预计让 GLM 阶段之前多花 6–12 分钟。V31 的 GLM 阶段按 8.8 小时截止收缩覆盖，这部分时间会挤掉一些 GLM 覆盖。该时间未在 Kaggle 实测。

## 撤回与停止

- 阶段 06 判为 withdraw：不打包、不提交，C1 照旧。
- C1 出分后提交 C3 一次。C3 − C1 ≤ −0.005：回到 C1，CRJ 归档；|Δ| < 0.005：视为无证据，不在公榜上调阈值；只有 ≥ +0.005 才考虑后续。
- 27B 路线不在本候选内。重启它至少需要：服务器实测 QLoRA 第一阶段 ≤ 12 小时、双 T4 上 4k 行推理 ≤ 35 分钟且有对齐与回退，并在同一折上比 S2 高 ≥ +0.02。V31 已含 3% 份额的 Qwen3.8-27B GSQ 读出器，冻结 27B 表征属于重复信号。
