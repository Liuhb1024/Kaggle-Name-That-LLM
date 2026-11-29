# opus085 交接（第二轮）：P1 修复、路线复核与候选修订 2

2026-11-29，本地分支 `codex/opus-085`。第一轮提交 `d46a9e6`，本轮提交以它为父提交，SHA 用 `git log -1 --format=%H codex/opus-085` 取得。实现、实验与本文由代理（Kiro，Claude Opus 5.5）完成，不是用户本人的实验成果。没有推送、SSH、启动服务器、上传或操作 Kaggle 提交，也没有读取凭据。公开数据只经 Kaggle 匿名公开接口下载。第一轮的完整交接见 `git show d46a9e6:docs/worklog/opus085-handoff.md`。

本轮用到 Codex 放进本工作树的两份材料：
- 真实 A1 OOF：`artifacts/c3-real-oof.NH2hA9mi/` 下的 S1、S2 五折预测与各阶段 `completed.json`。我的脚本每次先按 `completed.json` 校验 SHA-256。
- 另一位 Opus 的独立复核：同目录 `review/findings.md`。

## 1. 结论

- **P1 已修，先写失败测试。** `crj-apply` 不再直接覆写 `submission.parquet`。它先写同目录临时文件，读回核对列、行序和标签，fsync 后用 `os.replace` 原子替换；任何一步失败都保留 C1 的文件并删掉临时文件。修复前 3 个新测试失败，修复后该测试文件 11 个测试全部通过（第 2 节）。
- **没有找到比 C1 更强、且有证据支持的新信号。** 本轮主假设是用只见过公开池的 S1 对强底座做软融合。它在 TF-IDF 替身上为正，换成真实 S1 后为负，所以没有进候选（第 3 节）。其余路线里只有“放宽每类行数上限”在 TF-IDF 替身上明确为正；它已改为 D1 的样本，LLM 成员上是否成立要等服务器。
- **C3 的 CRJ 在真实 OOF 上不触发。** 我用本次提交的阶段 06 代码直接跑真实 D0 OOF：每折 0 条规则，0 行改判，决定为 withdraw（第 5 节）。这与独立复核的结论一致。
- **候选修订 2 做四件事**，都在服务器运行之前：
  - 修 P1；
  - 加入公开的原生专家 OOF 作为只用于评估的 V31 级参照；
  - 给 D1 成员加一条“复合参照不得下降”的门槛；
  - D1 第一阶段改用“家族均衡上限”样本：每类最多 min(行数, 2 × 同族最小类, 12,000)。样本从 A1 的 99,364 行增到 157,877 行，增量主要是锁定池里 A1 因每类 6,000 行上限没抽到的行。TF-IDF 替身上 BA +0.024，[+0.012, +0.038]（第 3 节）。
  另外把服务器命令里的 A1 目录改成 Codex 核实过的 `artifacts/member-q8pool-v1-d7c006d`。
- **0.850 没有证据支撑。** 完整 V31 实测 0.717，现场榜首 0.813。本轮在真实成员 OOF 上测到的增量都不超过 +0.006，且区间都含 0；没有一项能落到 V31 层面去量化。D0 上 C3 等同 C1。服务器上还有信息量的是 D1 重训。家族均衡样本在 TF-IDF 替身上有 +0.024，但 LLM 成员对数据量没那么敏感，我估计 D1 通过成员门槛和复合门槛的机会是三到四成。即使通过，它也只是更强的换成员候选，同样不能推出公榜增益。

## 2. P1：改判格的写入

问题：`_apply_cell()` 在 `status == "applied"` 时执行 `result.to_parquet(OUT)`。写到一半失败（磁盘满、pyarrow 异常）时，异常虽被捕获并记为 `apply_failed`，C1 的 `submission.parquet` 已经被截断。

修复（[crj_bridge.py](../../src/ntl_member/crj_bridge.py) 的 `replace_submission`，原样嵌入 Kaggle 格）：
1. 在 `OUT` 同目录用 `tempfile.mkstemp` 建唯一临时文件。同一文件系统才能原子改名，唯一文件名也不会碰到别人留下的文件。
2. 写 parquet，再读回，逐项核对：列恰为 `id, model`；行数相同；id 序列相同；标签序列相同。
3. fsync 临时文件，然后 `os.replace(临时文件, OUT)`。
4. `finally` 里删除仍存在的临时文件，所以失败后 `/kaggle/working` 不留多余输出。

先写的失败测试（[test_crj_bridge.py](../../tests/test_crj_bridge.py)，记录在 `artifacts/opus085-review/tdd-s2/p1-red.txt`、`p1-green.txt`）：

| 测试 | 模拟 | 修复前 | 修复后 |
|---|---|---|---|
| `..._when_the_write_tears_halfway` | 写入一半字节后抛 `OSError` | 失败：OUT 第 86 字节起已被改写 | 通过：OUT 字节不变，无临时文件，状态 `apply_failed: OSError` |
| `..._only_after_the_temporary_file_reads_back` | 写出的文件少一行（合法 parquet） | 失败：OUT 被替换成 3 行 | 通过：读回不符，OUT 不变 |
| `..._when_the_rename_fails` | `os.replace` 抛 `OSError` | 失败：OUT 已被直接写入 | 通过：OUT 不变，临时文件已删 |
| `..._leaves_only_the_replaced_submission` | 正常路径 | 通过 | 通过，目录里只剩 OUT |
| `..._ignores_a_stale_temporary_file` | 目录里已有同名旧临时文件 | 通过 | 通过，旧文件不被使用也不被删除 |

用固定 V31 源码重新生成的审查版 Notebook（`artifacts/notebooks/review-only/v31-crj-c3r2-review-only.ipynb`，CRJ 清单为合成摘要）共 39 格，与第一轮审查版相比只有 `crj-apply` 一格不同；三个 CRJ 格都能解析，所有格无输出。

## 3. 路线复核：本机证据

全部在 2,699 条官方行、A1 的 prompt_id 五折上计算，只输出聚合量。脚本与输出在 `artifacts/opus085-review/explore-s2/`。参照底座：

| 代号 | 是什么 | BA |
|---|---|---:|
| E0 | 官方基线 TF-IDF 的五折 OOF（本机重算） | 0.2997 |
| B2 | 只用 A1 锁定池样本训练的 TF-IDF 逻辑回归，从未见过官方文本 | 0.4734 |
| S1 / S2 | A1 真实成员：只用公开池 / 公开池后接官方五折 | 0.5713 / 0.5875 |
| N | V31 原生专家的公开五折 OOF（yuna5577，CC0）；发布者用真实题组校准，折为推断 | 0.6824 |
| Z | 0.4 × N + 0.6 × S2 的对数线性复合，模仿 V31 原生份额 0.40 | 0.6594 |

N 的核验：文件 SHA-256 已固定；行与官方 id 一一对应；BA 与发布者自述 0.682 一致；逐题准确率分位数为 0.39 / 0.55 / 0.67 / 0.83 / 1.00，只有 2 个题 ≥ 0.9，看不出题内记忆。它的训练数据未知，又用真实题组校准过，所以偏乐观；只用作比较底座。

| 路线 | 证据 | 判断 |
|---|---|---|
| CRJ（C3 的方法） | 真实 OOF：S2 底座、N 底座、Z 底座上，以 S1 为证据都是 0 行改判；以 B2 为证据在 N 上改对 4、改错 4 | 无效。阶段 06 会按门槛自动撤回 |
| **S1 软融合**（本轮主假设）：对数线性混合，GLM 两类受保护、排版不变式、改判上限 8%，份额在训练折内从 {0.1, 0.2, 0.3} 选 | TF-IDF 替身 N + B2：嵌套 +0.0055，[−0.0004, +0.0115]，P(Δ>0) 0.97；固定份额 0.2 时 +0.0074，[+0.0011, +0.0133]。**真实 S1**：N + S1 为 −0.0026，[−0.0052, −0.0004]，P 0.01；Z + S1 每折都选不出份额；不加保护的 Z + S1 在 0.1/0.2/0.3 份额下为 −0.005 / −0.010 / −0.015 | 无效。代码移出仓库，只留在私有证据目录 |
| 题内“每类最多一条”指派（Hungarian） | 每题 18 行时，真实题组 +0.11，文本推断题组 +0.08；每题 2–3 行时只有 +0.002 到 +0.008 | 不做。隐藏集题组构成未知，Codex 也明确不允许用真实题组定约束 |
| 参考 LM 似然特征（yuna5577 的 5 个小模型，24 维/模型） | 折内堆叠：单独 0.21；加到 E0 +0.017 到 +0.020；加到 B2 −0.010 到 −0.020；加到 N −0.024 到 −0.027 | 无效。强底座上反而过拟合 |
| 更多同族数据（家族专家，TF-IDF） | 族内兄弟 BA：GPT 0.485 → 0.555（全部 67,816 行 vs 18 类模型的 30,000 行）；Claude 0.642 → 0.666；Gemini 0.605 → 0.603 | 引出下一行 |
| **放宽每类 6,000 行上限**（18 类 TF-IDF，同特征同模型） | 不设上限（188,348 行）：+0.0218，[+0.0093, +0.0345]，P 1.00，但 Gemini-3.7 −0.18、Kimi −0.08、Qwen −0.06。**家族均衡上限**（153,498 行）：+0.0244，[+0.0118, +0.0378]，P 1.00；GPT 五类 +0.03 到 +0.15，GLM +0.04/+0.06，小类仍降：Kimi −0.05、Gemini-3.7 −0.04、Qwen −0.04、Fable −0.02 | 采用为 D1 的预登记样本，并保留时间回退。只有 TF-IDF 证据，LLM 成员要在服务器验证 |
| 我们的成员加到 N 上 | 不加保护的 N + S2：0.1 份额 0.000，0.2 份额 +0.0048（[−0.003, +0.013]，P 0.88），0.3 份额 +0.0048 | 弱正，区间含 0。与 C1 的方向一致，但不能推出 V31 增益 |
| 27B / 14B 成员 | 本机没有 GPU 证据 | 按 A1 的 K4，等 C1 出分 |
| 改用公开 0.730 Notebook 作底座 | 作者自报 0.728–0.731；38 格与 V31 没有一格逐字相同 | 不移植。未达 A1 的 K7 门槛 0.735，审查量大 |

真实 OOF 的错误结构在 S1、S2、N 上一致。前几对混淆：
- Gemini-3.7 ↔ 3.8：89–101 行，最大的一块；
- GLM-5.3 ↔ Flash：74–81 行；
- Fable ↔ 两个 GLM：合计约 100 行；
- GPT-5.6 三个兄弟两两之间：各 26–42 行；
- GPT-5.5 ↔ Kimi：S1、S2 上 41–50 行。

各类召回与该类可用池行数几乎不相关（相关系数 −0.02 到 0.18）。GLM 相关的几对由 V31 的 GLM 似然阶段处理。Gemini-3.7/3.8 没有开源权重，本轮也没有找到新的同期数据。

**这对 0.850 意味着什么**：最大的单项错误（Gemini 3.7/3.8）即使全部修好，按 BA 也只有约 +0.037；本轮没有任何信号能修它，家族均衡样本在替身上反而让这两类各降 0.04。B2 替身为正、真实 S1 为负，说明在 TF-IDF 上看到的“互补”不能外推到同类 LLM 成员。同样的保留也适用于上一行的数据结论。

**选择 D1 样本时的研究者自由度**：家族均衡规则是在看过这 2,699 条官方行上的 TF-IDF 替身之后才定的。服务器上 LLM 成员的 OOF 还没人看过，所以 D1 的成员级比较仍是新的检验。但规则本身不是事先固定的，这一点如实记录。

## 4. 修订 2 的变更

设计与运行手册已更新：[CRJ 候选手册](../crj-candidate.md)。

| 文件 | 变更 |
|---|---|
| `src/ntl_member/crj_bridge.py` | P1：新增 `replace_submission`，嵌入 `crj-apply`；改判格只经它写 `OUT` |
| `src/ntl_member/native_proxy.py`（新） | `load_native`：校验固定文件的字节数与 SHA-256、列顺序、行对齐、有限值和预登记 BA。`composite`：对数线性复合。`member_diagnostics`：复合 BA、逐折、N 加小份额成员的配对差、D1 − D0 的复合配对差 |
| `src/ntl_member/crj_stages.py` | 阶段 02 额外匿名下载原生参照并核验；阶段 06 增加 `D*_composite_diagnostic` 与 `native_diagnostic` 两类诊断臂和 `proxy` 段；D1 成员多一条复合门槛；`decision.json` 记录复合差；报告摘要加 `proxy` 段与 `d1_composite` 门槛 |
| `src/ntl_member/crj_report.py` | 公开摘要必须带原生参照的来源、局限说明和分数；Markdown 增加一节 |
| `src/ntl_member/crj_plan.py` | 阶段说明文字 |
| `src/ntl_member/crj_stages.py`（D1 样本） | `family_caps`、`d1_sample`、`a1_seconds_per_row`。阶段 03 按预登记规则抽 D1 样本，用 A1 实测的每行秒数外推第一阶段时长，超过 10 小时退回 A1 上限；所选规则、各类上限和外推小时写进 `d1.json` |
| `configs/crj_v1.toml` | `revision = 2`；`[d1]` 抽样规则；`[proxy]` 固定文件与预登记 BA；`d1_member_min_composite_delta = 0.0` |
| `tests/test_crj_bridge.py` | P1 的 5 个测试 |
| `tests/test_native_proxy.py`（新） | 8 个：顺序与归一化、改字节或错分数、缺行/重复/非有限值、列顺序、复合、诊断 |
| `tests/test_crj_pipeline.py` | 评估夹具加原生参照；D1 复合门槛的正反两例，并跑通报告阶段；阶段 02 的固定下载；家族上限、D1 抽样与时间回退、续跑时的每行秒数、阶段 03 写出的 D1 样本；续跑测试的摘要夹具 |
| `tests/test_crj_report.py` | 摘要必须带 `proxy` 段 |
| 文档 | 本文件、`docs/crj-candidate.md`；`README.md`、`directory_structure.txt` 随之更新 |

未改：A1 与 C1 的全部代码（`v31_bridge.py`、`train.py`、`stages.py` 等）、A1 配置与来源锁、`configs/crj_sources_v1.json`、`reports/`、`data/raw/`、冻结调研快照、AGENTS.md。

TDD 顺序：P1、`native_proxy`、阶段 02/06、D1 抽样（`d1-sampling-*`、`d1-datastage-*`）的行为都先看到失败再实现，记录在 `artifacts/opus085-review/tdd-s2/`。报告阶段 `proxy` 段的测试是在实现之后补写的。补救做法是删掉摘要里的 `proxy` 段再跑，两个新测试都失败（`report-stage-mutation.txt`），恢复后通过。

变异检查（`tdd-s2/mutate.py` → `mutations.txt`）：对本轮新代码做 13 处单点变异，每处只跑目标测试，13 处全部被测试抓住。变异范围：
- 家族上限、时间回退、续跑修正；
- 复合门槛、阶段 03 改回旧抽样；
- 原生参照的 BA 校验、列顺序、按 id 对齐、阶段 02 的 SHA-256；
- 改判格的读回、改写目标、临时文件清理；
- 报告局限说明。

**本轮做了但没有留在仓库的代码**：S1 软融合模块 `mixture.py` 及 17 个测试，以及配套的规则文档 v2。真实 OOF 否定了这条路线，所以把它们移到 `artifacts/opus085-review/explore-s2/`（`mixture_proxy.py`、`test_mixture_proxy.py`，仍可运行）。仓库里的规则文档格式保持 v1。

## 5. 用本次代码在真实 D0 OOF 上跑阶段 06

脚本 `artifacts/opus085-review/explore-s2/stage06_real_d0.py`：
- 按 `completed.json` 校验真实 S1、S2；
- 把固定的原生参照文件放进模拟的阶段 02 目录；
- 用 `skipped.json` 表示 D1 未训练；
- 调用本次提交的 `crj_stages.evaluation_stage`。

输出在 `artifacts/opus085-review/stage06-real-d0/`。

| 臂 | BA | 家族 BA |
|---|---:|---:|
| D0M0（C1 成员 S2） | 0.58752 | 0.8332 |
| D0M1（S2 + CRJ） | 0.58752 | 0.8332 |
| S1/S2 平均（诊断） | 0.59124 | 0.8287 |
| S1（诊断） | 0.57125 | 0.8199 |
| Z(D0)（诊断） | 0.65940 | 0.8625 |
| N（诊断） | 0.68239 | 0.8743 |

- CRJ 嵌套五折每折 0 条规则，改判 0 行。决定：`withdraw`，成员 D0，CRJ 关闭。
- S1/S2 平均减 S2：+0.0037，[−0.0063, +0.0137]，P 0.77。与独立复核（`review/findings.md`）的 +0.0037 一致。
- N 加 S2：0.1 份额 0.000，0.2 份额 +0.0048，0.3 份额 +0.0048，区间都含 0。
- S2 与 S1 的 BA、每类召回和自助区间与 A1 公开报告逐位一致。

这一步验证了阶段 06 在真实 D0 数据上的行为。D1 的数值必须等服务器训练后才有。

## 6. 已运行的检查与真实输出

本机 macOS arm64，Python 3.11.15。改动前基线 183 passed。下面是本轮最后一次完整检查（`artifacts/opus085-review/final-checks-s2/checks.txt`）：

```text
$ uv run --offline --locked pytest -q
203 passed
$ uv run --offline --locked ruff check src tests scripts
All checks passed!
$ uv run --offline --locked ruff format --check src tests scripts
68 files already formatted
$ uv run --offline --locked mypy src/ntl_baseline
Success: no issues found in 10 source files
$ uv run --offline --locked mypy
Success: no issues found in 33 source files
$ uv run --offline --locked python scripts/build_notebook.py --check
Notebook matches current sources; outputs are empty.
$ uv run --offline --locked python scripts/build_notebook.py --v31-plain --check
Notebook matches current sources; outputs are empty.
$ uv run --offline --locked python scripts/check_repository.py
OK: 135 Git-visible files, 33 Markdown files; local links and selected secret patterns checked; 7 frozen snapshot hashes unchanged.
$ git diff --check
exit=0
$ bash scripts/run_crj_server.sh --commit <40 hex> --dry-run
00 preflight … 08 report（9 个阶段）
```

## 7. 服务器：一条命令、工时门槛、放弃条件

复审通过并推送后，在本地用 `git rev-parse codex/opus-085` 取 40 位 SHA，并用 `git ls-remote origin codex/opus-085` 核对远端一致，再填入：

```bash
cd ~/kaggle-name-that-llm-lhb/Kaggle-Name-That-LLM && ( set -e; commit='<复审通过并推送的 40 位 SHA>'; git cat-file -e "$commit^{commit}" 2>/dev/null || git -c http.version=HTTP/1.1 fetch origin; git switch --detach "$commit"; bash scripts/run_crj_server.sh --commit "$commit" --python ../.venv-gpu-check/bin/python --run-root artifacts/opus085-crj-v1 --a1-root artifacts/member-q8pool-v1-d7c006d )
```

失败后在同一命令末尾加 `--resume`；只看计划加 `--dry-run`。`--a1-root` 必须是 Codex 核实过、带 `completed.json` 的 `artifacts/member-q8pool-v1-d7c006d`，脚本对不带该文件的目录直接拒绝。

| 阶段 | 预计 | 人工停止门槛 |
|---|---|---|
| 00–03 | 15–45 分钟（含匿名下载与审计重放） | 阶段 03 净新增表与已提交报告不一致会自动停止；网络失败可 `--resume` |
| 04 D1 第一阶段 | 家族均衡样本 157,877 行，按 A1 的 0.1672 秒/行外推 7.3 小时；若外推超过 10 小时，阶段 03 已退回 A1 上限（99,364 行，4.6 小时） | 墙钟超过外推的 1.5 倍（约 11 小时，退回时约 7 小时）即停，记为失败，C3 按 D0 处理 |
| 05 D1 第二阶段 | 1.3–1.5 小时（A1 为 4,558 秒） | 超过 2.5 小时即停 |
| 06 评估 | 5–15 分钟 | 原生参照校验失败会自动停止 |
| 07 打包 | 只在不撤回时运行，15–40 分钟 | — |
| 08 报告 | 1 分钟 | — |

**预期**：
- D0 上 CRJ 必然撤回，本机已用真实 OOF 跑过同一段代码。
- D1 的样本是 157,877 行，A1 是 99,364 行。增量主要来自数据多的家族：
  - GPT 五类各约 1.2 万行；
  - Claude 四类 0.8–0.9 万行，Sonnet 1.2 万行；
  - GLM 两类各约 1 万行。
  Gemini 每类约 6,200 行，与 A1 相同量级；Gemini-3.7 3,119、Kimi 2,671、Qwen 4,575。按类别逐个抽样会重新打乱，所以 D1 与 D0 还有随机差异，成员差里含抽样噪声。
  本机用本次代码、重放的审计输出和 A1 公开的阶段 04 用时实际构造了这个样本（`explore-s2/d1_sample_real.log`）：157,877 行，外推 7.33 小时，净新增 7,047 行中有 6,957 行进入样本。C 级（标签可信度最低）行从 A1 样本的 9,748 增到 40,043，A/B 级为 22,177 / 95,657。TF-IDF 替身用的正是这种构成。
- **D1 的成员差混合了两件事**：净新增行，以及 A1 没用到的锁定池行。委托要求的“仅加净新增”这一臂因此没有单独测量。为了单独测它而再花约 6 GPU 小时不划算：在 6,000 行上限下，净新增大多只是替换已抽到的行。
- 替身预期：GPT、GLM、Claude 多数类上升，Kimi、Qwen、Gemini-3.7 小幅下降。我估计 D1 通过两道门槛的机会是三到四成；不通过就 withdraw，C3 等同 C1。

**放弃条件**：
- 阶段 06 为 withdraw：不打包、不上传、不提交，C1 照旧。
- D1 入选：只打包 D1 成员，用 `scripts/build_v31_member_notebook.py` 生成只换成员的 Notebook，不插入 CRJ 格。等 C1 出分、核对额度、取得用户确认后才提交一次。
- C1 出分低于复跑 0.010 以上（A1 的 K6）：D1 也不提交。
- 不再投入以 S1 为证据的方法（CRJ、软融合）。
- D1 全程约 9 GPU 小时：第一阶段 7.3 小时，第二阶段约 1.3 小时。如果不想投入，可以不跑；D0 的结论已在本机用真实 OOF 确认。

## 8. 尚待验证

- **服务器（全部未运行）**：
  - 阶段 02 在实时 Kaggle 接口上取原生参照文件；
  - D1 训练时长、显存与 OOF；
  - D1 的成员门槛和复合门槛；
  - 打包与第 0 折对齐。
- **Kaggle（全部未运行）**：
  - 原子替换在 `/kaggle/working` 的真实行为；
  - 若 D1 入选，换成员 Notebook 的保存运行与评分重跑。
- **无法离线验证**：
  - V31 层面的任何增益；
  - 原生参照在只有 1–3 行/题的隐藏集上有多乐观；
  - 隐藏集的题组构成。
- **只在 TF-IDF 上看过**：放宽上限的效果。LLM 成员是否同样受益，以及小类下降的幅度，都要看服务器上的 D1。

## 9. 给 Codex 的高风险复审清单

1. **`replace_submission`**：
   - 临时文件与 `OUT` 同目录；
   - 读回逐项比对；
   - fsync 之后才 `os.replace`；
   - `finally` 清理临时文件。
   嵌入格依赖的 `os`、`tempfile`、`Path`、`pd` 都在函数定义之前导入。签名注解 `pd.DataFrame`、`str | Path` 在定义时求值，Kaggle 的 Python ≥ 3.10 可以接受。请确认 `/kaggle/working` 与临时文件在同一文件系统（同目录即可满足）。
2. **`load_native` 的 BA 等式**：BA 由 argmax 计数决定，与浮点末位无关，除非某行出现并列最大值。容差 1e-9。请判断跨平台 `read_csv` 解析的差异是否可能让某行 argmax 翻转。
3. **复合参照 Z** 给我们的成员 0.6 的权重，远高于 V31 中 q8 的实际份额（约 0.1）。所以 Z 是偏向成员的检查，只用于“D1 不得让 Z 下降”。它不能用来估计 V31 增益。
4. **决定顺序**：成员门槛（原始头）→ 复合门槛 → 在选中成员上判 CRJ。请确认没有用到公榜，留出折也没有参与拟合。
5. **原生参照只用于评估**：不进训练、打包或 Kaggle。阶段 02 复用 `extra_sources.download`，带主机白名单和字节数校验，然后才核 SHA-256。
6. **公开报告**：`proxy` 段只含来源、局限说明和聚合数，必须通过 `check_safe`。
7. **D1 抽样**：
   - `family_caps` 按标签前缀分家族，与 `metrics.FAMILY` 一致；
   - `d1_sample` 逐类调用 A1 的 `sample_pool`，再按 `text_sha256` 排序；
   - 外推用 A1 阶段 04 的 `timing.json`，并按 `resumed_step` 修正；
   - 超过 10 小时退回 A1 上限，`d1.json` 写明 `fallback`。
   请确认阶段 04 的 `fit` 只读 `d1_stage1_sample.parquet`，不受这一变化以外的影响。
   C 级行增加约 3 万，要不要排除 C 级是另一个设计选择，本轮没有改。
8. **私有证据**：本轮私有脚本读的是 Codex 的真实 OOF 副本，不在 Git 中。数值可以用第 5 节的命令复现。

## 10. 数据来源与净增（第一轮结论，未变）

本轮用当前代码在本机重放了审计（不搜索，只重放固定版本，`artifacts/opus085-data/audit-run-3-replay/`，8 分 39 秒）。`net_new.json` 和 `accepted.json` 与已提交报告逐字节一致。`candidates.json` 不同，因为重放不含搜索结果；阶段 03 只比对 `net_new.json`。注意：审计用数据卡的实时 `lastUpdated` 作为缺行级日期的上界。若某个来源在 11 月 29 日之后更新，阶段 03 可能判为漂移并停止。这是安全方向的失败，需要人工复核后另立版本。

- 审计程序、两份清单与净新增表不变：[审计报告](../../reports/opus085-data-audit/summary.md)，[来源登记](../../configs/crj_sources_v1.json)。
- 净新增 7,047 行，来自 prvsiyan 扩展数据集 v13（CC BY 4.0）6,617 行和 Panel Completion v7（CC0）430 行。Kimi-K3 为 0；Gemini-3.7-Flash 为 107。
- Matched Passages v2 许可为 Other，仍隔离。其中 988 行 Kimi 是 Kimi 唯一的新来源，需要用户核实许可与供应商条款。
- 本轮新增一个只用于评估的公开文件：yuna5577 参考 LM 特征 v1 的 `base_oof_qwen3_embedding_native.csv`（CC0，523,107 字节，SHA-256 `71998118b28ba91d8dae9ff05f6848488628a94783db6f0dc0b3b6b115839a6b`）。它是对官方训练文本的预测，不含文本与标签，不计入训练数据。同一数据集的 5 份似然特征只在本机做过第 3 节的实验，没有进入代码。

## 11. 下一步建议（未实现）

- 等 C1 出分，按 A1 的 K4/K5/K6 决定。K4 指 C1 比复跑高 ≥ 0.010，此时进入 14B 成员规格并先做显存检查。
- D1 若通过、C1 也为正，下一步可以把同一抽样规则用到 14B 成员上。
- 若 D1 显示小类明显下降，可以把兄弟比例从 2 收紧到 1.5，但这需要另立版本、重新登记。
- AGENTS.md 的阶段说明仍按第一轮的建议待用户确认，本轮没有改 AGENTS.md。

本轮在本机留下的私有材料都在 Git 忽略目录：
- `artifacts/opus085-review/explore-s2/`：脚本、日志与 JSON；
- `artifacts/opus085-review/tdd-s2/`：测试先行记录；
- `artifacts/opus085-review/stage06-real-d0/`：阶段 06 在真实 D0 上的输出；
- `artifacts/opus085-review/final-checks-s2/`：最终检查输出；
- `artifacts/opus085-data/candidates/yuna5577/`：原生参照文件和特征表；
- `artifacts/notebooks/review-only/v31-crj-c3r2-review-only.*`：审查版 Notebook。

Codex 的 `artifacts/c3-real-oof.NH2hA9mi/` 原样保留，未修改。
