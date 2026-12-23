# 评测输入输出协议与零泄漏审计规则

> 本文档规范模型提交物（Prediction）、基准测试样例（Benchmark Case）、零泄漏锁文件（`splits_lock.json`）以及打分报告（Scorecard）的统一 JSON Schema。

---

## 1. 坐标系与单位约定

- **长度单位**：毫米（`mm`），LDraw `1 LDU = 0.4 mm`。
- **坐标手性**：右手坐标系，$Y$ 轴向上（或显式在 `coordinate_frame` 字段声明 `"ldraw_y_down"`，由解析器自动执行绕 $X$ 轴 $180^\circ$ 转换至统一 $Y$-up 评测空间）。
- **旋转表示**：每个零件使用 $3\times 3$ 正交旋转矩阵 `rotation`（行主序 `[[r00, r01, r02], [r10, r11, r12], [r20, r21, r22]]`，满足 $R^\top R = I, \det(R) = +1$）和平移向量 `translation_mm: [tx, ty, tz]`。

---

## 2. 统一装配体表示（`Assembly`）

无论是 `MODEL-Creator-1` 的 `.ldr` 输出，还是 `Creator-base` 的 `Assembly Action IR` 回放结果，评测前统一序列化为如下结构：

```json
{
  "assembly_id": "case_t1_0001",
  "coordinate_frame": "y_up_mm",
  "parts": [
    {
      "instance_id": "p0001",
      "part_id": "3001.dat",
      "color_id": 4,
      "translation_mm": [0.0, 4.8, 0.0],
      "rotation": [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
      ],
      "aabb_min_mm": [-16.0, 0.0, -8.0],
      "aabb_max_mm": [16.0, 9.6, 8.0],
      "is_folded_group": false,
      "folded_children_count": 1
    }
  ],
  "metadata": {
    "model_name": "creator-base-stage2-ckpt40k",
    "num_action_steps": 142,
    "step_latency_ms": 18.4,
    "used_fold_steps": 6
  }
}
```

---

## 3. 零泄漏锁文件协议（`splits/splits_lock.json`）

为了杜绝预训练数据污染评测集，**任何数据构建脚本在拉取 OMR / LDraw / 外部网格时，必须把 `splits/splits_lock.json` 当作只读硬黑名单**：

1. **零件级隔离（T4）**：`excluded_ldraw_part_ids` 与 `excluded_external_mesh_hashes` 中列出的任何零件，禁止出现在预训练 6 层金字塔的任何一层（包括单件层、双件连接层、微结构层、完整模型层与渲染对齐层）。
2. **模型级隔离（T1 / T2 / T5 / T6）**：`heldout_omr_set_ids` 中列出的官方套装及其变体、子模型（`.mpd` 内嵌子文件）禁止进入训练与验证集。
3. **图像级隔离（T3）**：`heldout_real_world_image_hashes` 列出的真图 SHA-256 禁止进入任何视觉对齐数据。
4. **锁文件冻结**：一旦填充完成并进入训练阶段，必须写入 `manifest_sha256` 并打 Git Tag（如 `v1.0-lock`）。若后续扩充测试集，只能升级主版本号（`v1.1` / `v2.0`），严禁静默覆盖历史锁文件。

---

## 4. 评测结果 Scorecard 格式

所有基准评测完成后输出标准 `scorecard.json`，支持 `creator-bench diff` 做跨检查点/跨代自动回归对比：

```json
{
  "benchmark_version": "1.0.0",
  "split_lock_sha256": "<sha256>",
  "model_id": "creator-base-stage2-fp16",
  "created_at_utc": "2026-12-23T00:00:00Z",
  "tracks": {
    "T1": {"PhysValid": 0.94, "InvUtil": 0.97, "PartMM_mm": 1.35, "PA@2mm": 0.78, "RotErr_deg": 2.4, "CD_mm": 1.12},
    "T2": {"PhysValid": 0.92, "F-Score@2mm": 0.81, "CD_mm": 1.48, "NormalCons": 0.94, "ColorΔE": 5.8, "PartRatio": 1.04},
    "T3": {"PhysValid": 0.90, "Sil-IoU": 0.79, "Depth-Corr": 0.74, "MV-Coherence": 0.86, "VisSim": 0.78, "CraftScore": 0.82},
    "T4": {"Occ-IoU": 0.91, "Contact-AP": 0.88, "AnchorRecall": 0.89, "UnseenUsage%": 0.93, "DropRatio": 0.87},
    "T5": {"ValidReduct%": 0.42, "OptRecovery%": 0.84, "DefectFixed%": 0.91, "PreservRate%": 0.98},
    "T6": {"Free-PhysValid": 0.93, "DivCD": 18.5, "CraftScore": 0.81, "ScaleRetention": 0.86, "LatencyRatio": 1.14}
  }
}
```
