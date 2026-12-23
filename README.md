# Creator-Benchmark (`CreatorBench v1.0`)

> **面向通用 3D 模块化装配基座（[Creator-base](https://github.com/kyleliui1313-coder/Creator-base)）的六维量化评测基准与确定性打分引擎**

`Creator-Benchmark` 将评测数据锁、指标计算逻辑与模型训练仓库完全隔离，用于在 **预训练（Stage 0–1）→ 专精微调（Stage 2）→ RLVR 进化（Stage 3）** 的每一个检查点上，客观、防作弊、可复现地衡量 3D 装配模型的真实能力。

---

## 核心设计原则

1. **物理合法性一票否决（Hard Physics Gate）**：任何穿模（`> 0.05 mm`）、悬空断联或重心失稳的样本，其主质量分强制归零或单独拒收，杜绝“靠穿模堆表面来刷视觉/几何分”。
2. **评测代码与数据锁先于训练冻结（Zero-Leakage First）**：在构造第一条预训练样本前，通过 [`splits/splits_lock.json`](splits/splits_lock.json) 锁定留出零件 ID、未见 `.glb/.stl` 资产及留出 OMR 套装 ID，所有训练管线必须强制读取该黑名单进行去重。
3. **跨模型统一协议**：`MODEL-Creator-1 v1.1`（旧基线）、`Creator-base`（通用底座）与未来 `Creator 2` 专精模型使用完全一致的提交协议与确定性打分器，实现跨代纵向对比。
4. **防刷分抗投机（Anti-Hacking）**：所有主观性指标均拆解为可计算几何/物理代理指标，并引入外壳保真硬门控、未见件强制参与率、对称感知匹配与小样本盲测校准。

---

## 六项核心基准总览（T1 – T6）

| 基准 | 名称 | 输入 | 可用零件 | 核心考察能力 | 一票否决 / 核心量化指标 |
|---|---|---|---|---|---|
| **T1** | **限定零件重建** | 已有拼装模型 `640×640` 图片（4 视角 Easy / 单视角 Hard） | 原模型实际使用的零件及精确数量 | 视觉理解、空间定位、拼装能力 | `PhysValid`（门控）、`InvUtil`、对称感知 `PartMM_mm`、`PA@2mm`、`RotErr_deg`、`CD_mm` |
| **T2** | **开放零件重建** | 与 T1 完全相同的图片 | 完整 LDraw 零件库 | 自主选件、结构规划、拼装能力 | `PhysValid`（门控）、`F-Score@2mm`、`CD_mm`、`NormalCons`、6 视角 Lab `ColorΔE`、`PartRatio`、诊断差值 `Δ(T2-T1)` |
| **T3** | **现实物体重建** | 真实世界物体 `640×640` 图片（照片 / 产品图） | 训练期间接触过的零件 | 视觉抽象、结构迁移、创造性组合 | `PhysValid`（门控）、24 视角最佳对齐 `Sil-IoU`、`Depth-Corr`、`MV-Coherence`、独立冻结 `DINOv2-Large` `VisSim`、`CraftScore` + 20 例盲测校准 |
| **T4** | **未见新零件泛化** | 留出未见 LDraw 件 + 外部 `.glb/.stl`（含单件探针与含新件模型图） | 包含 10%–35% 零样本未见新零件的零件池 | `Mesh2Token` 通用几何表征、零样本接触配对与装配 | **T4-A 表征探针**：`Occ-IoU`、`Surf-CD_mm`、`Contact-AP`、`AnchorRecall@(1.5mm,10°)`<br>**T4-B 零样本装配**：`PhysValid`、`UnseenUsage%`、`SeatErr_mm`、`RotErr_deg`、`DropRatio` |
| **T5** | **结构简化与局部调整** | 待优化冗余模型 / 含局部缺陷的已有装配体 + 局部编辑指令/目标图 | 完整库（或指定增量件） | 零件精简、无损重构、精准局部修型（`MERGE / REPLACE / DELETE`） | **T5-A 结构简化**：外壳保真硬门控（`CD≤1.0mm ∧ NormalCons≥0.95`）下的 `ValidReduct%`、`OptRecovery%`<br>**T5-B 局部改型**：`DefectFixed%`、`PreservRate% ≥ 95%`、`EditSteps` |
| **T6** | **无图自由创造与千件压测** | 无目标图（仅模式/风格/尺度条件）或 500–2,000+ 件超大装配任务 | 完整库 + 3D BPE 递归子组件折叠 | 独立结构创造力、长程一致性、恒定 $O(1)$ 延迟扩展与子组件折叠 | **T6-A 自由创造**：`Free-PhysValid`、`DivCD`、`DivParts`、`FD-DINO`、`CraftScore`<br>**T6-B 千件压测**：`ScaleRetention`、`LatencyRatio ≤ 1.3×`、`FoldCoverage%`、`StepSaved%`、`SymErr_mm`、`PartEntropy` |

---

## 文档与目录结构

- **[docs/BENCHMARK_SPEC.md](docs/BENCHMARK_SPEC.md)**：CreatorBench v1.0 完整数学定义、门控公式、防作弊机制、样本分层与阶段验收标准
- **[docs/SUBMISSION_PROTOCOL.md](docs/SUBMISSION_PROTOCOL.md)**：模型预测输出格式规范、数据锁校验规则与打分报告 Schema
- **[splits/splits_lock.json](splits/splits_lock.json)**：已完整冻结（`frozen_v1.0`）的轻量零泄漏测试集锁文件：
  - **40 套精选官方 OMR 留出套装（仅占 2.91%）**（车辆 10 / 航空航天 8 / 建筑 7 / 机甲生物 7 / 600–2,655 件千件压测 8），保留 **1,333 套（97.09%）** 经 `ZeroLeakageGuard` 验证零重叠用于训练；
  - **80 张 T3 现实世界物体 `640×640` 真实照片**（含 **20 例人类盲测校准子集**），已直接内置于 [`assets/t3_real_world/`](assets/t3_real_world/) 并全部按 SHA-256 锁定，来源/协议清单见 [`splits/t3_real_world_manifest.json`](splits/t3_real_world_manifest.json)；
  - **15 个 OMR 零重叠未见几何 LDraw `.dat` 零件（T4 Set-L）** + **40 个程序化非 LDraw 外部 `.stl` 零件（T4 Set-X）**（合计 55 个零样本未见件，与 1,333 套训练集 **0 重叠**，Stage 0 还可自由从非 OMR 的 8,000+ 官方 LDraw 库追加单件探针且不占用任何 OMR 套装）。
- **[creator_bench/](creator_bench/)**：确定性评测核心库：
  - 几何对齐、对称感知 Hungarian 匹配、0.05 mm 物理门控、T1–T6 指标计算、Scorecard 回归对比
  - `ldraw.py`：完整递归 `.ldr/.mpd` 解析与导出（保留精确颜色码、`color 16` 跨子模型继承与任意连续 $3\times 3$ 旋转矩阵）
  - `leakage.py`：`ZeroLeakageGuard` 零泄漏黑名单校验 API（供 `Creator-base` 训练数据管线直接调用）
  - `generators/`：T4 Set-X 40 件非 LDraw `.stl` 生成器、T5-A 无损结构冗余拆分生成器、T5-B 局部可控缺陷注入器
- **[scripts/](scripts/)**：
  - `build_splits_lock.py`：从官方 OMR 索引与 T3/T4 清单可复现构建与冻结 `splits_lock.json`
  - `fetch_benchmark_cases.py`：一键拉取 40 套锁定的 OMR 留出 `.mpd`、导出 40 件 T4 `.stl` 并自动扩增生成 ~60 例 T5-A / 96 例 T5-B `.ldr` 评测对
  - `fetch_t3_images.py`：校验（或按需重拉）全部 80 张 `640×640` T3 现实照片的 SHA-256 完整性
  - `render_t1_t2_views.py`：为 40 套锁定 OMR 模型批量生成标准 4 视角 `640×640` 渲染图（支持 `ldview` 真实网格渲染或 `rebrickable` 参考图拉取）
- **[tests/](tests/)**：T1–T6 核心指标、门控防作弊、LDraw 解析往返、T3 80 张真图哈希锁、T4/T5 生成器与锁文件 SHA-256 单元测试

---

## 快速开始

```bash
# 1. 运行全部单元测试（含 T3 80 张真图与锁文件 SHA-256 完整性校验）
python3 -m unittest discover -s tests -v

# 2. 校验冻结的 splits_lock.json 与 80 张 T3 现实照片完整性
python3 -m creator_bench.cli validate-lock splits/splits_lock.json
python3 scripts/fetch_t3_images.py --verify-only

# 3. 导出 40 个 T4 Set-X 非 LDraw 外部 .stl 零件及真值接触锚点清单
python3 -m creator_bench.cli export-t4-stl data/t4_external_stl

# 4. 一键在本地物化 40 套锁定 OMR 留出模型 + T5-A/T5-B 多变体评测对（输出至 gitignored 的 data/）
python3 scripts/fetch_benchmark_cases.py --lock splits/splits_lock.json --out data/

# 5. 生成 T1/T2 的 640x640 视角图（本地有 LDView 零件库用 ldview，快速预览可用 rebrickable）
python3 scripts/render_t1_t2_views.py --backend ldview --ldraw-dir /path/to/ldraw --omr-dir data/omr_heldout --out data/t1_t2_renders

# 6. 直接评测任意 .ldr/.mpd 预测结果（T1）或审计训练集防泄漏清单
python3 -m creator_bench.cli eval-ldr-t1 --pred pred.ldr --gt gt.ldr
python3 -m creator_bench.cli audit-leakage --lock splits/splits_lock.json --manifest train_manifest.json

# 7. 运行内置自检并对比两个检查点的 Scorecard JSON
python3 -m creator_bench.cli self-test
python3 -m creator_bench.cli diff baseline_scorecard.json candidate_scorecard.json
```

---

## 直接评测大语言模型 / 多模态大模型（LLM / VLM）

`Creator-Benchmark` 内置零依赖的 **OpenAI 兼容接口评测器** 与 **免 API 网页聊天导出/打分模式**，可直接把 GPT / Gemini / Claude / DeepSeek / Qwen / Ollama 等大模型跑一遍，产出标准 `scorecard.json` 作为外部基线（后续用 `creator-bench diff` 与 `Creator-base` 同台对比）：

### 方式 A：通过 OpenAI 兼容 API 一键自动评测（支持纯文本 `T5A,T5B,T6A` 与多模态视觉 `T3`）

```bash
# 例 1：测 DeepSeek（纯文本结构简化 T5-A / 局部修复 T5-B / 自由创造 T6-A）
export DEEPSEEK_API_KEY="your_key"
python3 -m creator_bench.cli eval-llm \
  --base-url https://api.deepseek.com/v1 \
  --model deepseek-reasoner \
  --api-key-env DEEPSEEK_API_KEY \
  --tracks T5A,T5B,T6A \
  --limit 4 \
  --out reports/deepseek_r1

# 例 2：测多模态视觉大模型（OpenAI / Gemini OpenAI-compat / OpenRouter，含 640x640 T3 现实物体照片）
export OPENAI_API_KEY="your_key"
python3 -m creator_bench.cli eval-llm \
  --base-url https://api.openai.com/v1 \
  --model gpt-4o \
  --tracks T5A,T5B,T6A,T3 \
  --limit 4 \
  --out reports/gpt4o
```

### 方式 B：免 API 网页聊天手动评测（直接复制进 ChatGPT / Gemini / Claude 网页版）

```bash
# 1. 导出标准 Markdown 题目包（含系统提示词、LDraw 坐标表与 T3 图片路径）
python3 -m creator_bench.cli export-llm-prompts --tracks T5A,T5B,T6A,T3 --limit 4 --out work/llm_pack

# 2. 把网页模型的回复保存为 work/llm_pack/responses/<case_id>.txt 后一键自动打分
python3 -m creator_bench.cli score-llm-dir \
  --pack work/llm_pack \
  --responses work/llm_pack/responses \
  --model-id gemini-web-pro \
  --out reports/gemini_web_scorecard.json
```

> 可选加速依赖：在 GPU 工作站或评测机上可安装 `pip install -e ".[full]"`（引入 `numpy` / `scipy` / `trimesh`）以处理完整高密度三角网格与大规模点云。
