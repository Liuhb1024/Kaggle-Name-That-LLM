# opus085 交接：候选 C3（净新增数据 + 成对复判）

2026-11-29，本地分支 `codex/opus-085`，起点 `f8b310e59b5a0341c94a8718bf12f287a0fe947f`，A1 训练实现 `d7c006df026c06904e30239e48cb64845d815b82`。实现、数据检索和测试由代理（Kiro，Claude Opus 5.5）按[委托](../specs/opus085-brief.md)完成，不是用户本人的实验成果。没有 SSH、推送、上传、正式提交，也没有读取任何凭据；公开数据只经 Kaggle 匿名公开接口下载。

## 1. 结论

- **0.850 没有证据支撑。** 我方实测完整 V31 为 0.717，现场榜首 0.813。公开 V31 系列的可定位改进都在 ±0.013 以内：配对消融作者的 14 组提交差在 −0.006 到 +0.003，同代码重复提交也有 0.001–0.002 的波动，训练集回放为正的四个想法在公榜上全部为负。本候选在 V31 层面的效果预计在 ±0.005 以内，单次公榜无法分辨。
- **首选假设的两半都只得到部分支持。** 困难类的可用同题新样本：Kimi-K3 为 0，Gemini-3.7-Flash 只有 107 行（第 4 节）。基于 TF-IDF 的池训练成对专家在 CPU 替代基准上是负的：嵌套校准后改对 6、改错 9（第 5 节）。
- **实际选择**：C3 = C1 + 两个各自有门槛的部分。其一是审计通过的 7,047 行净新增数据，触发预先登记的 D1 重训门槛。其二是 CRJ 复判器，证据改用只见过公开池的 S1 成员，并用 Wilson 下界约束精确率。两部分在服务器上按四臂分开评估；都不过门槛时自动撤回，C3 等同 C1、不提交。
- **27B 不做。** V31 已含 Qwen3.8-27B GSQ 3-bit 读出器（份额 3%），冻结 27B 表征是重复信号。QLoRA 在 3090 Ti 上的时长和 Kaggle T4 推理时间都没有实测，而 V31 已经压到 8.8 小时截止。重启条件见 [CRJ 手册的“撤回与停止”](../crj-candidate.md#撤回与停止)。

## 2. 证据与关键代码位置

| 事实 | 位置或来源 |
|---|---|
| A1 成员：S1 0.57125、S2 0.58752、C0 0.44264，S2−C0 区间 [0.12528, 0.16444] | [summary.json](../../reports/member-q8pool-v1/summary.json) |
| S2 弱类：GLM-5.3 0.280、Fable-5 0.295、Gemini-3.7 0.400、GPT-5.6-Sol 0.420、GLM-Flash 0.427、Kimi 0.447；S1 在 Fable 0.383、Kimi 0.493、Gemini-3.7 0.447、Terra 0.660 上高于 S2 | 同上 `by_arm` |
| V31 成员与权重：q14v5 3.0、q8v5 2.0、n14b_clean 2.5、ll8v5 1.0、q25_14 1.0、DeBERTa 1.0，再加 prefit 核心、native 0.40、comp 0.15、GSQ-27B 0.03、Sinkhorn 0.30 | V31 固定源码 cell 21；`infer.py` 第 431–644 行 |
| gauss 头在推理时用最后一个适配器（全量模型）对官方训练行取特征 | `infer.py` 第 364–388 行 |
| GLM 似然阶段 8.8 小时截止，最多覆盖 30% 测试行 | cell 23、cell 28 |
| 最终后处理：同族残差 0.10、同族近平局类频调整、三条排版不变式；GLM 预测受保护 | cell 32 |
| A1 过滤 F1–F12 与 F5 日期上界 | [pool.py](../../src/ntl_member/pool.py) 第 81–161 行 |
| 公开 0.730：固定版本 374677122 首格标题写 0.728，slug 写 0.730，当前第 97 版首格写 0.731+；作者自报，未复现，低于 A1 的 K7 门槛 0.735 | Kaggle 公开 kernel 接口 |
| 公开 0.728：固定版本 374765946（第 9 版）自述私有副本 0.726，当前第 11 版；14 组配对提交与训练回放 | 同上 |
| 参考 LM 特征 v1：Kimi-K3 每段约 7 秒，作为 Kimi 检测器较差；按作者自己的基准，重分配方式约 +0.001 到 +0.004 | 数据卡与作者 Notebook |

Notebook 默认按 Kaggle 公开代码处理，再发布许可未逐份核实，因此 V31 及其衍生源码只放在 `artifacts/`，不进 Git。

## 3. 错误分类

依据：A1 S2 的每类召回（公开报告）、锁定池覆盖（本地重放，与公开报告逐字节一致）、本地 CPU 替代基准的成对可分性，以及本次审计的净新增。S2 的混淆矩阵只在服务器 `08-eval_s2/evaluation.json` 中，本机没有，所以“哪一对混淆”用 CPU 替代基准代表，只能当作方向性证据。

| 类 | S2 | 池行数（A 级占比） | 成对可分性（TF-IDF，官方行） | 归类 | 本次处理 |
|---|---:|---:|---|---|---|
| glm-5.3 | 0.280 | 9,927（3.9%） | 与 Flash 0.52–0.57；与 Fable 0.57–0.59 | 同题难区分；V31 GLM 似然阶段针对此处，修复程度未知（无 V31 OOF） | CRJ 排除 GLM；净新增 413 |
| claude-fable-5 | 0.295 | 7,865（37%） | 与 GLM 两类近随机 | 同题难区分（跨家族）；第二阶段降低召回（S1 0.383） | CRJ 候选方向；净新增 408 |
| gemini-3.7-flash | 0.400 | 3,012（只有 Vertex） | 与 3.8 为 0.54–0.57 | 缺行 + 错路由风险 + 同题难区分 | 净新增 107（10 月 Vertex）；Panel Completion 的 11 月行被 F5 剔除 |
| gpt-5.6-sol | 0.420 | 12,700（0%） | 与 Luna、Terra：池训练 0.70–0.74，只用官方行 0.59–0.61 | 同题难区分；标签可信度低（无 A 级） | 净新增 431，首批第一方路由的 A/B 级行 |
| glm-5.3-flash | 0.427 | 10,322（3.9%） | 同 glm-5.3 | 同 glm-5.3 | 净新增 423 |
| kimi-k3 | 0.447 | 2,671（0%） | — | 缺行（F6 只留 high 推理） | 净新增 0；隔离来源里有 988 行 high 推理 |

**最乐观可修正量**：S2 六个弱类的错误质量合计 (1−召回)/18 求和 ≈ 0.207 BA。其中两个 GLM 类约 0.072 归 V31 的 GLM 阶段，CRJ 不碰。若在 S1 每类召回高于 S2 的九个类上逐类改用 S1，只能多出约 +0.026 BA。真实的逐行上界需要服务器上 S1/S2 的联合 OOF。这些都是成员层面的数字，V31 层面会被稀释。从 0.717 到 0.850 需要 +0.133，超过只修 2 类的理论上限 0.111，也超过上面任何一项估计。

## 4. 数据检索、两份清单与净新增

程序：[extra_sources.py](../../src/ntl_member/extra_sources.py)，命令 [audit_extra_sources.py](../../scripts/audit_extra_sources.py)。登记与文件锁：[crj_sources_v1.json](../../configs/crj_sources_v1.json)（37 个条目，其中 9 个固定到逐文件字节数和 SHA-256）。公开聚合报告：[reports/opus085-data-audit](../../reports/opus085-data-audit/summary.md)。

- **候选清单** `candidates.json`：匿名搜索 “name that llm”“ntl” 各 5 页，加上登记条目，共 172 个数据集。每项记录当前与固定版本、许可、更新日期、启发式类别、决定和原因代码；审计过的来源另附完整谱系记录。决定分布：audit 7、quarantine 2、exclude 9、not_text 19、skip 135、待复核 0。
- **审计通过清单** `accepted.json`：只列有净新增行的来源。字段包括版本、文件哈希、许可与署名链接、上游谱系、请求→返回 ID 计数、供应商、路由、生成日期范围与行级日期覆盖率、prompt 来源、可信等级、各规则剔除数和代理标记。
- **规则顺序**（`audit_rows`）：官方题目同源变体 → 与锁定池精确重复，或继承锁定池的剔除原因 → 上游谱系（已排除来源、已直接审计的原件、未核验谱系）→ 新来源中 10 月 28 日裁定后的代理行 → A1 的 F1–F7（隔离来源按许可已批准的假设计算潜在量）→ Gemini-3.7 只认 Vertex → 同标签字符 3–5 gram 余弦 ≥ 0.80 的近重复 → 新来源之间的标签冲突与重复 → 对官方的 F9/F10。

| 来源（版本） | 行数 | 净新增 | 主要剔除 |
|---|---:|---:|---|
| prvsiyan/prvsiyans-extended-name-that-llm-dataset（13，CC BY 4.0） | 15,226 | 6,617（A 3,455 / B 3,162） | 官方题目变体 4,426；F3 1,520；裁定后代理 952；F6 725；锁定池重复 702；继承 F5 266 |
| coltondowning/ntl-panel-completion（7，CC0） | 1,745 | 430（全部 qwen，B 级） | F3 多段文本 1,077；F5 238 |
| markbarney/ntl-matched-passages-five-models-1k（2，Other） | 4,964 | 0；隔离潜在 3,959 | 许可待批；Gemini 999 行 F5 |
| markbarney/ntl-matched-passages-four-models（2，Other） | 597 | 0 | 全部官方题目变体 |
| anilmittal/ntl-clean-master-pool（2，CC0 重新打包） | 166,346 | 0 | 锁定池重复 133,311；继承剔除；9,863 行指向已直接审计的 prvsiyan 原件；179 行谱系未核验 |
| tensura911/ntl-v101-tpu-data（1） | 215,809 | 0 | 全部为锁定池行 |
| ankiteshtiwari exact 系列（3 个） | 17,419 / 17,009 / 5,358 | 0 | 继承 exact-gens-v3 的改写剔除；未在 v19 中的 tells-v4 行谱系未核验 |

净新增按类：Fable 408、Opus-4-6 344、Opus-4-8 354、Opus-5 385、Sonnet 392、Gemini-3.1 412、Gemini-3.6 391、**Gemini-3.7 107**、Gemini-3.8 387、GLM-5.3 413、GLM-Flash 423、GPT-5.5 434、Luna 440、Sol 431、Terra 423、Astra 409、**Kimi 0**、Qwen 894，合计 7,047。按来源和等级的完整表格在 `net_new.json` 的 `by_class_source_tier`。独立新 prompt 493 个；向锁定池已有 prompt 补入 430 个（prompt, 类别）格，生成 15,551 对跨类同题配对。Gemini 按日期：截止前通过 1,297、截止前剔除 1,437、截止后剔除 3,136；没有 10 月 8 日之前的行。

**偏差与缺口**：
- prvsiyan 的 `new2` 题目由 Claude 按“社区复原的官方题目”文风撰写。贴近官方 prompt 质心的行已由 F10 剔除，但题目分布仍偏向官方。
- 接受了裁定前的代理行 1,579 条，已单独计数。
- Panel Completion 的 qwen 行 em dash 比例偏高，作者在卡片中自述；这里只审计，不据此剔除。
- 各上游作者都用官方样本统计做过挑选，例如长度和题目文风，因此任何评估都带选择偏差。
- Kimi 唯一的新路线是隔离中的 Matched Passages（988 行，Moonshot 路由、high 推理）。要用它，需用户核实许可和供应商条款并作为下一版批准。

**重放证据**：本地用 A1 的三份原件、来源锁和排除名单重放 D0：188,348 行、65 个来源，A/B/C 为 18,722/96,454/73,172；`stage1_sample.parquet`、`pool_rows.parquet` 与此前本地验证逐字节一致，`audit_summary.json` 与公开报告完全一致。服务器阶段 03 会用 A1 运行目录重算，净新增表与已提交报告不一致就停止。

## 5. 方法：CRJ 与本地替代基准

实现：[crj.py](../../src/ntl_member/crj.py)。`fit_rules` 在第 121 行，`apply_rules` 在第 48 行，后者原样嵌入 Kaggle；`nested_evaluation` 在第 186 行。规则是有方向的 `a → b`，只在以下条件同时成立时改判：
- base 的 top-2 恰为 {a, b}，且当前预测为 a；
- 证据模型对 b 的对数优势 ≥ 阈值；
- 排版不变式允许 b；
- 该行不受保护；
- 全局改判不超过 3%。

注册要求见 [CRJ 手册](../crj-candidate.md)，全部在折内完成。证据模型选 S1 的理由：
- 它只用公开池训练，在全部官方行上都是样本外；
- 它不在 V31 的混合里；
- 它在 9 个类上的召回高于 S2。

CPU 替代基准（本机可重建，无泄漏：池训练模型从未见过官方文本；E0 是官方基线 OOF）：

| 基准（base / 证据） | BA 前 → 后 | 改判 | 改对 / 改错 / 中性 | 按 prompt 自助抽样 95% 区间 |
|---|---|---:|---|---|
| 首选假设版：池训练 TF-IDF 成对专家，在池训练 TF-IDF 基础模型（0.4734）上，嵌套校准 | 0.4734 → 0.4723 | 27 | 6 / 9 / 12 | — |
| 同上，在 E0（0.2997）上 | 0.2997 → 0.2963 | 51 | 12 / 21 / 18 | — |
| CRJ 预登记参数：base E0，证据为池训练 TF-IDF | 0.2997 → 0.3074 | 37 | 23 / 2 / 12 | [+0.0041, +0.0119]，Δ>0 比例 1.0 |
| CRJ：base 为 E0 与池模型平均，证据为池模型（证据已在 base 里） | 0.4908 → 0.4908 | 0 | 未注册方向 | — |
| CRJ：base 为池模型，证据为 E0（证据更弱） | 0.4734 → 0.4734 | 0 | 未注册方向 | — |

这些基准只支持**机制层面**的推断：Wilson 下界门槛在证据独立且更强时能净改对，在证据冗余或更弱时不出手。它们不能推出 q8pool 上的增益量，更不能推出 V31 或公榜上的增益。最难的几对用只含官方行的折内专家也接近随机（0.52–0.59），说明 TF-IDF 信号本身不够，与池数据缺行无关。

## 6. 四个对比臂与预先登记的决定

服务器阶段 06（[crj_stages.py](../../src/ntl_member/crj_stages.py) 第 408 行）计算 D0M0、D0M1、D1M0、D1M1，另加 S1 单独与 S1/S2 平均两个诊断臂。输出每类召回、混淆矩阵、家族内指标、各折、按长度分段，以及按 prompt 配对的 10,000 次自助抽样。四臂在全部 2,699 条官方行上都可公正比较。V31 层面没有可公正比较的样本。

本地审计后，弱类（S2 召回 < 0.5）净新增合计 1,782 行，高于 1,000 的门槛，服务器会执行 D1 重训（阶段 04–05）。决定规则写在代码里，运行中不可调：
- 换用 D1 成员需 Δ ≥ +0.005 且 Δ>0 比例 ≥ 0.90；
- 启用 CRJ 需嵌套净改对 ≥ 5、Δ > 0、Δ>0 比例 ≥ 0.90，且全量拟合至少注册一个方向；
- 两者都不过时 withdraw。

| 阶段 | 估时（未实测，按 A1 实测外推） |
|---|---|
| 00–03 | 约 15–35 分钟（本机完整审计约 6 分钟） |
| 04 D1 第一阶段 | 约 4.5–5 小时（A1 为 16,619 秒，样本量接近） |
| 05 D1 第二阶段 | 约 1.3–1.5 小时（A1 为 4,558 秒） |
| 06–08 | 约 30–60 分钟 |
| Kaggle 增量 | S1 读出约 6–12 分钟，挤占 GLM 覆盖；改判 < 1 分钟 |

## 7. 变更文件与 diff

```bash
git diff --stat f8b310e59b5a0341c94a8718bf12f287a0fe947f..codex/opus-085
git diff f8b310e59b5a0341c94a8718bf12f287a0fe947f..codex/opus-085 -- src tests scripts configs
```

- 新增代码：`src/ntl_member/{extra_sources,crj,crj_bridge,crj_stages,crj_pipeline,crj_plan,crj_report}.py`、`scripts/{audit_extra_sources.py,build_crj_notebook.py,run_crj_server.sh}`。
- 新增配置：`configs/crj_v1.toml`、`configs/crj_sources_v1.json`。
- 新增测试：`tests/test_{crj,crj_bridge,crj_pipeline,crj_report,extra_sources}.py`。
- 新增报告：`reports/opus085-data-audit/`（聚合计数，无文本、无 id、无路径）。
- 新增文档：`docs/crj-candidate.md`、本文件、`docs/specs/opus085-brief.md`（用户委托原文，原样纳入版本库）。
- 共享改动：`scripts/check_repository.py` 增加 `reports/opus085-*` 的白名单校验，并在 `tests/test_repository_guard.py` 增加对应测试。README、`docs/running.md`、`docs/worklog/README.md`、`docs/member-public-data.md` 增加链接或带日期的补充；`directory_structure.txt` 重新生成。
- 未改：A1 与 C1 的全部代码、`configs/member_q8pool_*`、来源锁、门槛、`reports/member-q8pool-v1/`、`data/raw/`、冻结调研快照、AGENTS.md。用当前代码和同一输入重新生成的 C1 Notebook，JSON 内容与本地审查版 `c1-d7c006d-v1.ipynb` 完全一致；按委托，该审查版与 375441363 的 36 个单元一致。

## 8. 已运行的检查与真实输出

本机 macOS arm64，Python 3.11.15，`uv sync --locked --offline` 从缓存建环境。改动前基线为 135 passed，ruff、mypy、两个 Notebook `--check`、仓库检查全部通过。下面是最终一次的输出（`artifacts/opus085-review/final-checks/checks.txt`）：

```text
$ uv run --offline --locked pytest -q
183 passed in 9.42s
$ uv run --offline --locked ruff check src tests scripts
All checks passed!
$ uv run --offline --locked ruff format --check src tests scripts
66 files already formatted
$ uv run --offline --locked mypy src/ntl_baseline
Success: no issues found in 10 source files
$ uv run --offline --locked mypy
Success: no issues found in 32 source files
$ uv run --offline --locked python scripts/build_notebook.py --check
Notebook matches current sources; outputs are empty.
$ uv run --offline --locked python scripts/build_notebook.py --v31-plain --check
Notebook matches current sources; outputs are empty.
$ uv run --offline --locked python scripts/check_repository.py
OK: 133 Git-visible files, 33 Markdown files; local links and selected secret patterns checked; 7 frozen snapshot hashes unchanged.
$ git diff --check
exit=0
$ bash scripts/run_crj_server.sh --commit <40 hex> --dry-run
00 preflight: CPU: verify the A1 run by digest, official train, folds and V31 source
```

测试先行记录（`artifacts/opus085-review/tdd/`）：
- `crj.py` 和 `extra_sources.py` 先因模块不存在而失败，随后转绿。
- 隔离潜在量和裁定后代理行剔除两项行为：先在关闭修复时得到 2 failed，恢复后 8 passed。
- 仓库守卫的新测试在旧检查器上 2 failed，现在 3 passed。
- `crj_bridge.py`、`crj_report.py`、`crj_stages.py`、`crj_pipeline.py` 是先写实现再补的测试，不符合先失败后实现的规则，这里如实记录。补救做了 13 种变异、共 17 次运行：删掉精确率下界、留出折泄漏、排版守卫、官方题目变体、近重复、Gemini 路由、下载主机校验、报告路径校验、提交顺序校验等。第一轮 4 种变异没被抓住，补测试后全部抓住（`mutations/results*.txt`）。编排和阶段代码的 GPU 部分只能靠替身测试，服务器上的真实行为仍待验证。

另外两项真实数据检查：
- 用固定 V31 源码生成审查用 C3 Notebook（`artifacts/notebooks/review-only/`，CRJ 清单为合成摘要，仅供审查）：39 格，无输出，新插入的格都能解析，去掉 CRJ 格后与 C1 逐格相同。
- 完整审计在本机跑了两次：第一次发现隔离来源的潜在量被许可规则清零，修复后第二次得到已提交的报告。

## 9. 尚待验证

- **服务器（全部未运行）**：
  - 阶段 01 的显存峰值、吞吐，以及与 V31 的对齐；
  - 阶段 03 能否在 A1 运行目录上逐数重现已提交的净新增表；
  - D1 重训时长与 OOF；
  - 四臂的真实数值与决定；
  - 打包时 S1 第 0 折的对齐和锚点；
  - 子进程读出是否避开了 A1 打包时遇到的显存竞争。
- **Kaggle（全部未运行）**：
  - C3 的保存运行与评分重跑；
  - S1 读出的真实耗时，以及它挤掉的 GLM 覆盖；
  - 隐藏测试上的改判行数，以及 3% 上限是否触发；
  - 双 T4 上读出用 fp16，离线证据用 bf16，两者差异会不会让阈值附近的行翻转。
- **无法离线验证**：V31 层面的增益，以及 V31 是否已经修好了这些混淆对（没有可信 V31 OOF）。
- **需要用户决定**：
  - Matched Passages 的许可与供应商条款，这决定 Kimi 是否有新数据；
  - 本候选是否在 C1 出分后提交；
  - AGENTS.md 的阶段边界文字，建议见第 12 节。

## 10. 给 Codex 的高风险复审清单

1. **留出折**：`crj.nested_evaluation` 对第 k 折只用其余四折拟合；`fit_rules` 的精确率母体是“真值 ∈ {a, b} 的训练行”，不能混入留出行。
2. **证据独立**：S1 只来自 A1 阶段 04（池训练）。`evaluation_stage` 把 S1 读自 `05-eval_s1/pred.npz`、S2 读自 `06-stage2/f*/pred.npz`，并由 `load_predictions` 检查各折 id。
3. **GLM 排除与保护**：规则里不能有 GLM，Kaggle 改判格还要保护被判为 GLM 的行。排版不变式与 V31 cell 32 的三条规则逐字一致。
4. **回退路径**：`crj-readout`、`crj-apply` 的任何异常都只改 `CRJ_STATUS`，保留 C1 的提交；超过上限时整体停用；FAST_COMMIT 只做冒烟。请确认这些不会掩盖 C1 自身的失败（C1 的成员断言没有动）。
5. **时间预算**：S1 读出放在 comp_stack 之前，会推迟 GLM 阶段；V31 的 TF-IDF 聚类在 4k 行上约需几分钟，也会在读出里重复一次。
6. **净新增的合法性**：
   - prvsiyan `train_regen*` 的识别依据是 `source_prompt_id`；
   - 新来源裁定后的代理行一律剔除；
   - 重新打包的 CC0 行沿用原来源许可；
   - Gemini-3.7 只认 Vertex；
   - 重放对比要求净新增表逐数一致，跨机器的浮点余弦是否可能让个别行跨过 0.80 或 0.50 阈值，请判断。
7. **D1 拼接**：`d1_rows` 把审计行映射成 A1 池的列（`prompt_group` 用 `classify_row` 的结果），拼接后 `row_key` 唯一。抽样沿用 A1 的 `sample_pool` 与每类上限。
8. **决定规则**：`evaluation_stage` 先按 D1 门槛选成员，再判 CRJ；CRJ 全量规则在所选成员上重拟合。请确认没有用到公榜，也没有在留出折上调参。
9. **公开报告白名单**：`crj_report.check_safe` 拒绝 text、id、prompt 字段、换行和本地路径；`candidates.json` 里只有许可名、类别和原因代码，不含数据卡正文。
10. **匿名下载**：只用 `urllib`，不带 Authorization；重定向只允许 `www.kaggle.com` 和 `storage.googleapis.com`；大小与登记不符即失败，且不留部分文件。

## 11. 复审通过后的服务器命令

还没有远端 commit，这里不写 SHA。复审通过并推送后，在本地用 `git rev-parse codex/opus-085` 取 40 位 SHA，并用 `git ls-remote origin codex/opus-085` 核对远端一致，再填入下面的命令。A1 运行目录按工作记录为 `artifacts/member-q8pool-v1`。

```bash
cd ~/kaggle-name-that-llm-lhb/Kaggle-Name-That-LLM && ( set -e; commit='<复审通过并推送的 40 位 SHA>'; git cat-file -e "$commit^{commit}" 2>/dev/null || git -c http.version=HTTP/1.1 fetch origin; git switch --detach "$commit"; bash scripts/run_crj_server.sh --commit "$commit" --python ../.venv-gpu-check/bin/python --run-root artifacts/opus085-crj-v1 --a1-root artifacts/member-q8pool-v1 )
```

失败时在同一命令末尾加 `--resume`，只看阶段计划加 `--dry-run`。完成后：
- `artifacts/opus085-crj-v1/completed.json` 给出决定和包路径；
- 公开报告写入 `reports/opus085-crj-v1/`；
- 决定为 withdraw 时不打包、不提交。

## 12. 建议的 AGENTS.md 补充（需用户确认后再改）

> 2026-11-29 起：opus085 候选在 ntl_member 路径上审计 v19 之外的公开来源，只接受许可合格、逐行规则通过、非官方题目变体的行；按 A1 同配方重训 D1 成员，并以只见过公开池的 S1 作证据做成对复判。门槛预先登记在 configs/crj_v1.toml，不按公榜调整；C1 出分后、取得用户确认再提交一次。

本次在本机留下的私有材料都在 Git 忽略目录：`artifacts/opus085-data/`（候选原件、D0 重放、审计输出）、`artifacts/opus085-review/`（检查与测试记录、CPU 替代基准）、`artifacts/v31-asset-cache/`（固定 V31 源码）、`artifacts/notebooks/review-only/`，以及 `data/raw/name-that-llm/`（官方 ZIP 经导入命令写入）。
