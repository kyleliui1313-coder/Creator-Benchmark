# CreatorBench v1.0 量化评测规格书

> 本文档定义 `Creator-Benchmark`（`CreatorBench v1.0`）全部 **6 项基准测试（T1 – T6）** 的数学公式、硬门控（Hard Gates）、防刷分机制、样本分层与阶段验收标准。
>
> **统一物理单位**：所有空间坐标、距离误差、碰撞穿透阈值均以**真实毫米（mm）**计量（LDraw 换算固定为 `1 LDU = 0.4 mm`），严禁做单位球归一化。

---

## 0. 全局基础协议与硬门控

### 0.1 通用物理合法性门控（`PhysValid`）

对于任意预测装配体 $\hat{A} = \{(\hat{c}_i, \hat{R}_i, \hat{t}_i, \hat{k}_i)\}_{i=1}^{\hat{N}}$（其中 $\hat{c}_i$ 为零件类型 ID，$\hat{R}_i \in SO(3)$ 为旋转矩阵，$\hat{t}_i \in \mathbb{R}^3$ 为平移向量，$\hat{k}_i$ 为颜色 ID），定义其确定性物理合法性二值门控：

$$\text{PhysValid}(\hat{A}) = \mathbb{I}\Big[\max_{i < j} d_{\text{pen}}(i, j) \le 0.05\,\text{mm}\Big] \cdot \mathbb{I}\big[\text{CC}(\hat{A}) = 1\big] \cdot \mathbb{I}\big[\text{Stable}(\hat{A})\big]$$

其中：
- **零穿模判定**：任意两零件真实三角网格间的最大穿透深度 $d_{\text{pen}}(i,j) \le 0.05\,\text{mm}$（允许合法插接公差与贴合接触，禁止实体穿插）；
- **单连通判定**：在真实接触图 $G = (V, E_{\text{contact}})$ 中，除显式声明的合法分离件外，连通分量数 $\text{CC}(\hat{A}) = 1$（禁止悬浮零件）；
- **静态稳定判定**：$\text{Stable}(\hat{A})$ 要求至少有一个零件落地（底面与支撑平面距离 $\le 0.2\,\text{mm}$）且整体质心在支撑多边形凸包内的水平投影裕度 $\ge 0$（或通过静态力平衡求解）。

> **全局防作弊原则**：所有单样本质量分在报告总分时均提供两组统计——**门控主分（Gated Score，凡 `PhysValid=0` 该样本质量分归零）**与**纯几何参考分（Un-gated Diagnostic）**。排名与阶段晋级**只认门控主分**。

### 0.2 全局刚体对齐协议（Rigid Alignment）

由于预测模型可能存在整体平移偏移或绕竖直轴（$Y$ / $Z$ 轴，视坐标系约定，默认与 LDraw/Creator-base 一致为 $Y$ 轴竖直）的整体朝向差异：
- 在计算几何与零件位置误差前，先使用 **Kabsch 刚体对齐（$SE(3)$，严格禁止缩放 $s \equiv 1$）** 将预测装配体 $\hat{A}$ 对齐到真值 $A$；
- 对视觉输入包含明确相机视角的任务（T1/T2 4 视角），只允许在预设离散对称角集合或全局平移下微调，防止靠大角度旋转掩盖视角理解错误。

### 0.3 视觉渲染与输入协议

- 所有合成评测图像统一采用 **`640×640`** 分辨率，使用真实零件三角网格渲染（严禁使用 MultiBox 包围盒近似），固定光照与透明/中性背景；
- 颜色对比统一在 **CIELAB** 感知均匀空间进行，避免 RGB 欧氏距离失真。

---

## 1. T1：限定零件重建（Constrained-Inventory Reconstruction）

| 字段 | 定义 |
|---|---|
| **输入** | 已有拼装模型的 `640×640` 图片（拆分为 **T1-Easy：4 标准视角** 与 **T1-Hard：单视角**） |
| **可用零件** | 原模型实际使用的精确零件清单及数量（Inventory Multiset $\mathcal{I}$） |
| **核心考察能力** | 视觉理解、空间定位、任意角精确拼装能力 |

### 1.1 量化指标

1. **物理合法率 `PhysValid`**（硬门控）：$\in \{0, 1\}$，样本集取均值。
2. **清单合规与利用率 `InvUtil`**：
   - **严格约束（门控）**：预测使用的任一零件类型计数 $\hat{n}_c$ 不得超过给定清单 $n_c$（超限视为违规，`InvCompliant = 0`）；
   - **利用率**：
     $$\text{InvUtil} = \frac{\sum_{c \in \mathcal{I}} \min(\hat{n}_c, n_c)}{\sum_{c \in \mathcal{I}} n_c} \in [0, 1]$$
3. **对称感知 Hungarian 零件级匹配（Kuhn-Munkres）**：
   对清单中每类零件 $c$，构建预测实例与真值实例之间的二分图代价矩阵：
   $$C_{ij} = \|\hat{t}_i - t_j\|_2 + \lambda_{\text{rot}} \cdot \theta_{\text{sym}}(\hat{R}_i, R_j; \mathcal{G}_c)$$
   其中 $\mathcal{G}_c \subset SO(3)$ 为零件 $c$ 的固有几何旋转对称群（如 $1\times 1$ 圆柱的 $C_\infty$、$2\times 4$ 砖的 $C_2$、无对称件的 $\{I\}$），对称感知旋转误差定义为：
   $$\theta_{\text{sym}}(\hat{R}, R; \mathcal{G}_c) = \min_{S \in \mathcal{G}_c} \arccos\left(\operatorname{clip}\left(\frac{\operatorname{tr}((\hat{R} S)^\top R) - 1}{2}, -1, 1\right)\right)$$
   由最优匹配 $\pi^*$ 导出三项精确指标（默认 $\lambda_{\text{rot}} = 10\,\text{mm}/\text{rad}$）：
   - **平均零件位置误差 `PartMM_mm`**：$\frac{1}{|M|}\sum_{(i,j)\in M} \|\hat{t}_i - t_j\|_2$（越低越好，单位 mm）；
   - **2 mm 零件定位准确率 `PA@2mm`**：在总真值零件数 $N$ 中，同时满足 $\|\hat{t}_i - t_j\|_2 \le 2.0\,\text{mm}$ 且 $\theta_{\text{sym}} \le 5^\circ$ 的比例；
   - **平均旋转误差 `RotErr_deg`**：$\frac{1}{|M|}\sum_{(i,j)\in M} \theta_{\text{sym}}(\hat{R}_i, R_j; \mathcal{G}_c)$（越低越好，单位度）。
4. **外表面双向 Chamfer 距离 `CD_mm`**（辅助宏观几何指标，避免内部对称互换被误判）：
   在对齐后的预测与真值**可见外表面**均匀采样 $K = 10{,}000$ 点（剔除被完全遮蔽的内腔面）：
   $$\text{CD}_{\text{mm}}(\hat{P}, P) = \frac{1}{2}\left(\frac{1}{|\hat{P}|}\sum_{x\in\hat{P}}\min_{y\in P}\|x-y\|_2 + \frac{1}{|P|}\sum_{y\in P}\min_{x\in\hat{P}}\|y-x\|_2\right)$$

### 1.2 防刷分设计
- 同类零件顺序置换、对称件等效旋转均通过对称群 $\mathcal{G}_c$ 与 Hungarian 匹配自动消歧；
- 禁止用未在清单内的零件或超出数量的零件替代；
- 必须同时报告 **T1-Easy（4 视角）** 与 **T1-Hard（单视角）**，单独暴露背面补全与空间幻觉问题。

---

## 2. T2：开放零件重建（Open-Vocabulary Reconstruction）

| 字段 | 定义 |
|---|---|
| **输入** | 与 **T1 完全相同** 的 `640×640` 图片集合 |
| **可用零件** | 完整 LDraw 零件库（动态词表 `E_vocab`） |
| **核心考察能力** | 自主选件、结构规划、拼装能力 |

### 2.1 量化指标

> **核心原则**：开放词表下存在大量等价结构方案（如用 $1\times 4$ 替代两个 $1\times 2$），因此 T2 **严禁**按单件 ID 精确匹配扣分，必须转向**物理 + 外观几何 + 法线 + 色彩 + 经济性**联合评测。

1. **物理合法率 `PhysValid`**（硬门控）。
2. **外表面 `F-Score@2mm`**（主几何指标，默认 $\tau = 2.0\,\text{mm}$）：
   $$\text{Prec}(\tau) = \frac{1}{|\hat{P}|}\sum_{x\in\hat{P}} \mathbb{I}\!\left[\min_{y\in P}\|x-y\|_2 \le \tau\right], \quad \text{Rec}(\tau) = \frac{1}{|P|}\sum_{y\in P} \mathbb{I}\!\left[\min_{x\in\hat{P}}\|y-x\|_2 \le \tau\right]$$
   $$\text{F-Score}@2\text{mm} = \frac{2 \cdot \text{Prec}(2.0) \cdot \text{Rec}(2.0)}{\text{Prec}(2.0) + \text{Rec}(2.0)}$$
3. **外表面双向 Chamfer 距离 `CD_mm`**：与 T1 定义相同。
4. **表面法线一致性 `NormalCons`**（防“用方块堆出锯齿去蹭 Chamfer 分”）：
   对最近邻表面点对 $(x, y^*(x))$ 与 $(y, x^*(y))$ 计算单位法线点积均值：
   $$\text{NormalCons} = \frac{1}{2}\left(\frac{1}{|\hat{P}|}\sum_{x\in\hat{P}} |\hat{n}_x \cdot n_{y^*(x)}| + \frac{1}{|P|}\sum_{y\in P} |n_y \cdot \hat{n}_{x^*(y)}|\right) \in [0, 1]$$
5. **6 视角感知色差 `ColorΔE`**：在 6 个标准正交/等轴视角渲染预测与真值图，在前景交集像素上计算 CIELAB $\Delta E$ 均值（越低越好）。
6. **零件经济比 `PartRatio`**：
   $$\text{PartRatio} = \frac{\hat{N}}{N_{\text{gt}}}$$
   合理区间为 $[0.65, 1.35]$；若 $\hat{N} \gg N_{\text{gt}}$ 说明模型只会用碎件堆体素，若 $\hat{N} \ll N_{\text{gt}}$ 且几何未损则属于优质简化。
7. **T1–T2 诊断差值 `Δ(T2 - T1)`**：
   由于输入图片完全一致，直接对比同一批样本上的指标差：
   $$\Delta_{\text{CD}} = \text{CD}_{\text{T2}} - \text{CD}_{\text{T1}}, \quad \Delta_{\text{Valid}} = \text{PhysValid}_{\text{T2}} - \text{PhysValid}_{\text{T1}}$$
   - 若 T1 高、T2 低 → 瓶颈在**自主选件与宏观结构规划**；
   - 若 T1、T2 均低 → 瓶颈在**视觉理解或底层装配语法**。

---

## 3. T3：现实物体重建（Real-World Object Reconstruction）

| 字段 | 定义 |
|---|---|
| **输入** | 真实世界物体的 `640×640` 图片（实拍照片 / 工业产品图，含未知相机姿态） |
| **可用零件** | 训练期间接触过的零件库 |
| **核心考察能力** | 视觉抽象、结构迁移、创造性组合 |

### 3.1 量化指标（无 3D 积木真值场景）

1. **物理合法率 `PhysValid`**（硬门控）。
2. **24 视角最佳姿态轮廓交并比 `Sil-IoU`**：
   对预测的 3D 模型按 24 个标准方位角/仰角渲染剪影 $M_v$，与输入真图分割前景掩码 $M_{\text{in}}$ 做尺度与平移居中对齐后取最优匹配：
   $$\text{Sil-IoU} = \max_{v \in \{1..24\}} \frac{|M_v \cap M_{\text{in}}|}{|M_v \cup M_{\text{in}}|}$$
3. **相对深度相关性 `Depth-Corr`**：
   在最佳匹配视角 $v^*$ 上，将预测模型的渲染深度图 $D_{v^*}$ 与独立冻结单目深度估计器（如 Depth-Anything v2）在输入图前景区域估计的相对深度 $D_{\text{in}}$ 计算 **Spearman 秩相关系数** $\rho_s \in [-1, 1]$（防止“纸片正面贴图、侧面扁平”）。
4. **多视角语义一致性 `MV-Coherence`**（防“单面好看、背面稀烂”）：
   在绕物 8 个均匀水平视角渲染图上提取独立冻结 **`DINOv2-Large`** 特征向量 $\{f_1, \dots, f_8\}$，测量相邻视角及跨视角的语义连贯度，并校验背面实体完整度（非空洞壳体）。
5. **独立视觉语义相似度 `VisSim`**：
   使用**严禁参与模型训练**的冻结 `DINOv2-Large` 提取输入真图与最佳匹配视角渲染图的归一化嵌入余弦相似度：
   $$\text{VisSim} = \cos\big(\phi_{\text{DINO}}(I_{\text{in}}),\, \phi_{\text{DINO}}(I_{v^*})\big)$$
6. **工艺审美指数 `CraftScore`**（4 项纯几何无监督指标加权合成，$\in [0, 1]$）：
   $$\text{CraftScore} = 0.30 \cdot \text{SkinRatio} + 0.25 \cdot \text{AntiStep} + 0.25 \cdot \text{SymScore} + 0.20 \cdot \text{PartCompactness}$$
   - **`SkinRatio`（外皮光滑率）**：外露顶面/侧面中由光面板（Tile）、斜面（Slope）、弧面（Curved）及非裸露凸点表面覆盖的面积占比；
   - **`AntiStep`（抗阶梯锯齿度）**：外表面连续斜/曲面邻域的法线平滑度，惩罚粗糙体素台阶；
   - **`SymScore`（主动对称度）**：对声明具有左右/前后对称先验的品类（车辆、飞机、机甲等），镜像翻转后外表面 Chamfer 误差映射为 $\exp(-\text{CD}_{\text{mirror}} / 4.0\,\text{mm})$；
   - **`PartCompactness`（零件紧凑度）**：单位体积/包络表面积所用的有效大件整合效率，惩罚无意义的 $1\times 1$ 碎片堆砌。
7. **人类盲测校准集（Human Calibration Subset）**：
   固定抽取 **20 张**代表性现实照片，每逢重大里程碑进行双盲 AB 对比（人工按 1–5 分评估“像不像、结构是否合理、是否像玩家会拼出来的作品”），并计算自动综合分与人类评分的 Spearman 相关性，确保代理指标未发生偏离。

---

## 4. T4：未见新零件泛化（Unseen-Part Zero-Shot Generalization）

> **核心目的**：直接检验 `Creator-base` 最关键的差异化能力——**开放 3D 词表（`Mesh2Token`）与任意新零件（`.dat / .glb / .stl`）的零样本理解与装配**。

### 4.1 样本构成（零泄漏硬隔离）
从预训练数据中**永久剔除**两类资产并写入 `splits/splits_lock.json`：
- **Set-L（LDraw 留出族）**：50–100 个从未进入任何训练层的 LDraw 零件（涵盖非常规斜面、弧形面板、特殊铰链/夹具、非标连接器）；
- **Set-X（跨体系外部网格）**：30–50 个非 LDraw 体系的自定义 `.glb / .stl` 零件（异形插槽、卡扣、球铰、定制机械件）。

### 4.2 子测试 T4-A：单件几何与接口表征探针（无需拼完整模型，Stage 0 即可测）

冻结 `Mesh2Token` 权重，仅输入未见零件网格（按真实 mm 采样 `512×7` 点云），评测 4 项硬指标：

1. **体积占位 IoU（`Occ-IoU`）**：通过固定探针查询未见零件 3D 占据栅格，与真实网格体素化真值计算交并比（$\uparrow$）。
2. **表面几何重构误差（`Surf-CD_mm`）**：表征解码出的表面点云与真实网格表面双向 Chamfer 距离（mm，$\downarrow$）。
3. **接触热图平均精度（`Contact-AP` & `F1@0.3mm`）**：将未见零件与合法配对件拼合后，表面距离 $\le 0.3\,\text{mm}$ 的点标为正例接触区，计算预测接触概率图的 Average Precision 与 F1（$\uparrow$）。
4. **局部接触锚点召回与法线精度（`AnchorRecall@(1.5mm, 10°)` & `NormErr_deg`）**：
   对每个真实功能接口（凸点/插孔/销轴/铰链轴/贴合面中心），检查 `Mesh2Token` 输出的 16 个局部锚点中是否存在至少一个锚点同时满足位置误差 $\le 1.5\,\text{mm}$ 且法线夹角 $\le 10^\circ$；同时记录命中锚点的平均法线误差 `NormErr_deg`（$\downarrow$）。

### 4.3 子测试 T4-B：零样本新零件装配（端到端）

给定包含 **10%–35% 未见新零件** 的参考图与零件池（所有新零件仅现场跑一次 `Mesh2Token` 写入动态词表 `E_vocab`，严禁更新任何权重）：

1. **物理合法率 `PhysValid`**（硬门控）。
2. **新件实际参与率 `UnseenUsage%`**（防刷分锁）：
   $$\text{UnseenUsage\%} = \frac{\text{模型实际合法装配的未见新零件数}}{\text{任务中要求的未见新零件数}}$$
   **硬门槛**：若 `UnseenUsage% < 80%`，该样本判失败（防止模型“故意避开不认识的新件，全用旧零件硬拼”来骗分）。
3. **新件落位误差 `SeatErr_mm` 与新件旋转误差 `RotErr_deg`**：仅在未见新零件子集上统计装配落位距离误差（mm）与对称感知旋转误差（°）。
4. **泛化衰减比 `DropRatio`**：对比同一模型在“全部已见件（T1）”与“含未见件（T4-B）”上的性能保持度：
   $$\text{DropRatio} = \frac{\text{PA@2mm}_{\text{T4-B}}}{\text{PA@2mm}_{\text{T1}}}$$
   越接近 `1.0` 说明开放词表泛化越接近无损（目标 $\ge 0.85$）。

---

## 5. T5：结构简化与局部调整（Simplification & Localized Editing）

> **核心目的**：专门量化 `Creator-base` 的编辑动作族（`MERGE / REPLACE / DELETE`）是否真正学会“用更少零件保持更好外形”与“只改局部不毁全局”。

### 5.1 子测试 T5-A：冗余结构无损简化

- **样本构造**：取优质真实结构 $A^*$（如 1 块 $2\times 4$ 板、整块大弧面、整段结构梁），通过确定性程序化**合法拆分**生成碎片化冗余输入 $A_{\text{frag}}$（例如拆成 4 块 $1\times 2$ 或 8 块 $1\times 1$，使 $N_{\text{frag}} > N^*$，且外形几乎不变）。模型从 $A_{\text{frag}}$ 出发执行 `MERGE / REPLACE / DELETE` 输出简化结果 $\hat{A}$。
- **外壳保真硬门控（缺一不可，防“靠瞎删零件刷精简率”）**：
  $$\text{FidelityGate}(\hat{A}, A_{\text{frag}}) = \text{PhysValid}(\hat{A}) \;\land\; \big(\text{CD}_{\text{mm}}(\hat{A}, A_{\text{frag}}) \le 1.0\,\text{mm}\big) \;\land\; \big(\text{NormalCons}(\hat{A}, A_{\text{frag}}) \ge 0.95\big) \;\land\; \big(\text{SeamSplit}(\hat{A}) \le \text{SeamSplit}(A_{\text{frag}})\big)$$
  其中 `SeamSplit` 检查关键受力接缝是否出现退化性通缝（错缝咬合强度不得下降）。
- **核心量化指标**：
  1. **有效精简率 `ValidReduct%`**：
     $$\text{ValidReduct\%} = \text{FidelityGate} \cdot \frac{\max(0,\, N_{\text{frag}} - \hat{N})}{N_{\text{frag}}}$$
  2. **最优恢复率 `OptRecovery%`**（归一化到真实可精简空间，消除不同样本冗余比例差异）：
     $$\text{OptRecovery\%} = \text{FidelityGate} \cdot \frac{N_{\text{frag}} - \hat{N}}{N_{\text{frag}} - N^*}$$
     （若模型找到比 $A^*$ 更优且仍过门控的合法方案，允许 $> 100\%$，汇总均值时可选截断至 $120\%$ 防极端值主导）。

### 5.2 子测试 T5-B：局部定向改型与缺陷修复

- **样本构造**：对正常装配体注入可控局部缺陷或局部改型需求（如：单侧悬空件、局部穿模件、车头光面缺口、轮拱高度调整、对称残缺），要求模型在原有装配体上执行局部编辑，而不是推倒重来。
- **核心量化指标**：
  1. **目标达成 / 缺陷修复率 `DefectFixed%`**：注入缺陷完全消除且整体 `PhysValid = 1`（或目标局部区域满足指定几何/对称条件）的比例。
  2. **未改动区保留率 `PreservRate%`**（硬门槛 $\ge 95\%$，防推倒重写）：
     定义非编辑目标区零件集合 $U$，计算编辑前后位姿完全保持不变（平移变化 $\le 0.1\,\text{mm}$、旋转变化 $\le 0.5^\circ$ 且零件 ID 不变）的比例：
     $$\text{PreservRate\%} = \frac{|\{u \in U : \text{unchanged}(u)\}|}{|U|}$$
  3. **编辑步数效率 `EditSteps`**：完成有效修复所需的实际动作步数与理论最小编辑步数之比（$\downarrow$，理想值 $\approx 1.0\text{–}1.5$）。

---

## 6. T6：无图自由创造与千件压测（Unconditional Generation & Large-Scale Stress）

> **核心目的**：检验底座脱离“照图抄作业”后的独立结构生成能力，以及 `64 Global Super-Tokens + ≤256 Local Fine Parts + 3D BPE Recursive Folding` 在超大规模零件数下的真实可扩展性。

### 6.1 子测试 T6-A：无图自由创造（Unconditional / Style-Conditioned）

- **输入**：不给任何目标图，仅给模式/风格/目标尺度条件（例如 `mode=free`, `target_parts ∈ [80, 300]`, 批量采样 $M = 64$ 个随机种子）。
- **量化指标**：
  1. **自由生成物理合法率 `Free-PhysValid`**：$M$ 个样本中 `PhysValid = 1` 的比例（$\uparrow$）。
  2. **几何多样性 `DivCD`**：所有合法生成样本两两对齐后的平均外表面 Chamfer 距离（mm，$\uparrow$，防模式坍缩成同一辆车/同一块方块）。
  3. **选件多样性 `DivParts`**：两两样本零件分布的 Jensen-Shannon 散度（$\uparrow$）。
  4. **分布真实度 `FD-DINO`**：将生成模型的 6 视角渲染图与留出真实 OMR 模型渲染图送入冻结 `DINOv2-Large`，计算 Fréchet Distance（$\downarrow$，衡量整体造型分布是否像真实高水平作品而非抽象堆叠）。
  5. **工艺审美指数 `CraftScore`**：与 T3 定义完全一致（`SkinRatio / AntiStep / SymScore / PartCompactness`）。

### 6.2 子测试 T6-B：千件级扩展与子组件折叠压测（Scalability & 3D BPE Stress）

- **样本分桶**：严格划分为三档规模——**小规模 `< 200` 件**、**中规模 `200 – 600` 件**、**大规模 `600 – 2,000+` 件**。
- **量化指标**：
  1. **尺度保持率 `ScaleRetention`**：
     $$\text{ScaleRetention} = \frac{\text{Score}_{600\text{–}2000+}}{\text{Score}_{<200}}$$
     同时考察 `PhysValid` 与 `F-Score@2mm` 在大件数下是否断崖式崩溃（目标 $\ge 0.80$）。
  2. **单步推理延迟比 `LatencyRatio`**（验证恒定 $O(1)$ 上下文窗是否真正生效）：
     $$\text{LatencyRatio} = \frac{t_{\text{step}}(N = 2000)}{t_{\text{step}}(N = 200)}$$
     **硬目标**：$\text{LatencyRatio} \le 1.30\times$（验证固定 464 Tokens 机制没有被外部搜索/碰撞检测拖成 $O(N^2)$）。
  3. **子组件折叠覆盖率 `FoldCoverage%`** 与 **步数节省率 `StepSaved%`**：
     - `FoldCoverage%`：通过 `FOLD` 动作被复用/镜像/铰接整体放置的零件占总零件数比例；
     - `StepSaved%`：$1 - \frac{\text{实际决策步数}}{N_{\text{total}}}$。
  4. **长程对称漂移 `SymErr_mm`**：在大规模对称结构（车体两侧、双翼、建筑立面）上，左右镜像对应部位的对齐 Chamfer 误差（mm，$\downarrow$），检测 1,000+ 步后的长程结构漂移。
  5. **零件熵 `PartEntropy`**（防千件靠无脑复制同一块砖刷出来）：
     $$H_{\text{parts}} = -\sum_{c} p_c \log_2 p_c$$
     与对应规模真实 OMR 模型的零件熵分布对齐检查，防止重复砖刷件数。

---

## 7. 预训练阶段验收映射（Stage Gate Matrix）

为匹配 `Creator-base` 的 6 层自底向上预训练金字塔，并非每个阶段都要跑全套 6 项测试，而是按能力解锁顺序逐层验收：

| 训练阶段 | 必测基准 | 核心通关门槛（建议首版基线） |
|---|---|---|
| **Baseline（MODEL-Creator-1 v1.1）** | T1-Car 子集 / T6-A 车类子集 | 存档旧代基线 Scorecard，作为所有后续迭代的基准线 |
| **Stage 0（`Mesh2Token` 预训练）** | **T4-A**（单件表征与接口探针） | `Occ-IoU ≥ 0.88`, `Contact-AP ≥ 0.85`, `AnchorRecall@(1.5mm,10°) ≥ 0.85` |
| **Stage 1（通用物理语法底座预训练）** | **T4-B（无图/线框子集） + T5-A + T5-B + T6-A/B** | `Free-PhysValid ≥ 0.90`, `OptRecovery% ≥ 65%`, `PreservRate% ≥ 95%`, `LatencyRatio ≤ 1.30×` |
| **Stage 2（原生 `640×640` 视觉融合）** | **T1 + T2 + T3 + T4-B**（全 6 项齐跑） | `T1 PhysValid ≥ 0.92`, `T1-Easy PA@2mm ≥ 0.70`, `DropRatio ≥ 0.80`, `T3 Sil-IoU ≥ 0.75` |
| **Stage 3（RLVR / GRPO + QAT INT8）** | **全套 T1 – T6**（FP16 vs INT8 回归对比） | 全项 `PhysValid ≥ 0.96`，INT8 相对 FP16 任意核心指标掉点 `< 2%` |
