# FaceGuard 方法设计与实验结果审核总览（Experiment Audit Guide）

本文档面向课程验收与方法/结果审核，完整汇总 **FaceGuard** 系统的研究问题、零泄露数据集划分、两条核心技术路径的全部模型与超参数设定、Baseline 0 痛点改进实测、**实验 1～5 全部定量指标（含 1000× Video-level Bootstrap 95% 置信区间）**，以及代码、权重、图表与本地可交互演示入口的路径索引。

---

## 一、研究问题、双模式兼容与五态业务决策矩阵

### 1.1 研究问题
> 给定受保护人物的 1～3 张真实参考照与一段待核查视频（含多人同框、画质退化或局部片段剪辑），如何以跨帧人脸轨迹为单元，联合参数高效微调的视觉鉴伪主干（`GenD-CLIP`）与画质门控时序融合网络（`TrackTempoNet`），在抑制真实视频频闪与背景路人误报的同时，准确识别针对该人物的 AI 换脸/篡改行为并定位可疑时间段 `[t_start, t_end]`？

### 1.2 双模式统一（50% Reference Dropout）
第二级 `TrackTempoNet` 在训练期对身份特征通道 `[s_id_mean, s_id_max, has_ref]` 施加 `p = 0.50` 的随机置零（**`Reference Dropout`**）：
- **定向肖像维权模式（`has_ref = 1`，上传 1～3 张参考照）**：输出目标人物五态精准裁决，隔离无关路人与非目标伪造；
- **全员通用多脸鉴伪模式（`has_ref = 0`，不传参考照）**：同一模型权重自动退化为通用多脸实时监测（如 Google DFD Test-10 通用 AUROC `0.9623`、Celeb-DF-v2 通用 AUROC `0.9027`）。

### 1.3 以人脸轨迹（Tracklet）为单元的五态输出矩阵
| 编号 | 条件组合 | 业务状态 (`BusinessState`) | 视频标注与处理策略 |
| :---: | :--- | :--- | :--- |
| 1 | 匹配参考照 (`P_id ≥ 0.32`) + 低伪造风险 | **🟢 本人·真实出镜** (`TARGET_REAL`) | 绿框安全放行 |
| 2 | 匹配参考照 + 时序高伪造风险 / 检出可疑区间 | **🔴 肖像侵权告警** (`TARGET_FORGERY_ALERT`) | 粗红框高亮 + 输出 `[t_start, t_end]` + 区分 `IDENTITY_SWAP` / `REENACTMENT` |
| 3 | 不匹配参考照 + 低伪造风险 | **⚪ 无关人物** (`UNRELATED_REAL`) | 细灰框静默弱化，不报风险 |
| 4 | 不匹配参考照 + 时序高伪造风险 | **🟠 非目标人物伪造** (`NON_TARGET_FORGERY`) | 定向模式不触发本人侵权误警；溯源模式提示并支持 `1:N` 检索 |
| 5 | `min_side < 48 px` 或画质门控 `g_t < 0.25` 占比 `≥ 70%` | **⚪/🟡 低清免强判** (`LOW_QUALITY_SKIP / REVIEW`) | 低质低风险静默略过，低质高风险转存疑复核 |

---

## 二、数据集分工、零泄露规则与身份映射规则（`data_tools/splits.py`）

| 数据集 | 规模与用途 | 零泄露划分规则 | 身份映射 (`IDENTITY_SWAP` vs `REENACTMENT`) |
| :--- | :--- | :--- | :--- |
| **FaceForensics++ (`c23`)** | 1,000 `original` + 4,000 伪造 (`DF / F2F / FS / NT`)，按官方划分 `720 / 140 / 140` 源视频 | 同一源视频 ID 及其派生片严格同属一个 split；**绝不用 FF++ 同视频作身份匹配正例**；多人镜头由同源真实帧与篡改帧像素 `MAE_patch` 自动区分前景目标与背景路人 | `DF/FS` 的 `A_B` 以换脸供给方 `B` 为受害肖像；`F2F/NT` 的 `A_B` 以底片本人 `A` 为受害肖像 |
| **FF++ 局部像素混剪集** | 本地平滑 5 帧余弦过渡真-假-真混剪：验证集 `65` 段（自 FF++ val），测试集 `115` 段（自 FF++ test），外加 Preset Case 2 (`42.12s`) | 仅来自对应 `val/test` split，绝不跨越训练集 | 仅篡改中心时段 `[t_start, t_end]` 标注为伪造 |
| **FF++ FaceShifter (`c23`)** | 测试集 `140` 对真假视频 | **0 帧参与任何训练**；纯未见高保真换脸算法盲测 | `A_B` → 目标受害肖像 `B` |
| **Google DFD (`c23`)** | `363` 真 + `3,068` 假（28 演员 × 16 场景），共 `2,346` 条可用评测主轨迹 | 按演员编号严格三切分：**14 训练演员 (`01..14`) / 4 验证校准演员 (`15..18`) / 10 盲测演员 (`19..28`)**（跨划分混演片段直接剔除）；强制要求**参考照与待测视频场景编号 `scene` 不同** | `A_B__scene` → 受害肖像 `B` |
| **Celeb-DF-v2** | 官方 `List_of_testing_videos.txt` 共 `518` 段终极盲测视频（`178` 真 / `340` 假）+ 跨访谈参考集 `966` 对 | **0 帧参与训练**；肖像维权强制选取**同一明星的不同访谈视频（`interview_id` 不同）**提取参考照 | `idA_idB_xxxx` → 受害肖像 `idB` |

---

## 三、两条核心训练路径模型设定与超参数总表

### 3.1 路径一（Stage 2A）：静态视觉鉴伪主干 `GenD-CLIP`（`src/models/gend_clip.py`、`train/cloud_train_gend.py`）

- **参数高效微调机制**：冻结 >99.9% 的预训练 CLIP ViT 主干参数，仅解冻全部 **`LayerNorm` 仿射参数 $(\gamma, \beta)$**、二分类鉴伪线性头 `head_binary (D→2)` 与 3 类辅助语义头 `head_type (D→3, REAL/IDENTITY_SWAP/REENACTMENT)`。
- **同源配对采样与损失**：`FF++ train` 每个 mini-batch 严格由同源视频 `(Real, Fake)` 成对构成（`bs=128` 帧 = `64` 对；`ViT-L/14` 采用 `32 对 × 2 grad_accum` 等价 128 帧），对 L2 归一化 `[CLS]` 表征 $z_i$ 优化超球面度量联合损失：
  $$\mathcal{L}_{\text{GenD}} = \mathcal{L}_{\text{CE}} + 0.1\,\mathcal{L}_{\text{align}}(z) + 0.5\,\mathcal{L}_{\text{uniform}}(z) + 0.2\,\mathcal{L}_{\text{CE}}^{\text{type}}$$
- **对称降质增强（`PairedSymmetricAugmentor`）**：对成对 `(Real, Fake)` 施加**参数完全一致**的水平翻转、亮度/对比度扰动、高斯模糊、`48~96 px` 下采样-放大退化与 JPEG 压缩，阻断分辨率/压缩捷径。
- **优化器与跨库早停**：Adam (`lr: 1e-5 → 3e-4` 1-epoch warmup → 余弦退火至 `1e-5`, `weight_decay=0.0`, `bf16` 混合精度)，每轮在 `Google DFD` 非测试集（`400` 段平衡子集）监控跨库 AUROC 选取最优断点，防止在 `FF++ val` 源域过早过拟合。

| 模型变体 | 主干网络 | 总参数量 | 可训参数量 | 可训比例 | `[CLS]` L2 归一化 + 度量损失 | 对称降质增强 | 训练 Epoch | 权重体积 |
| --- | --- | ---: | ---: | ---: | :---: | :---: | ---: | ---: |
| `b4_baseline0` | EfficientNet-B4 (DeepfakeBench) | 19.3 M | 0 (预训练冻结) | — | 无 | 无 | 现成基准 | 70.98 MB *(外置)* |
| `clip_b16_lp` | CLIP ViT-B/16 | 85,803,269 | 3,845 | **0.0045%** | 否 | 否 | 6 | 18 KB |
| `clip_b16_lora1` | CLIP ViT-B/16 (LoRA `r=1`) | 85,969,157 | 169,733 | **0.1974%** | 否 | 否 | 6 | 712 KB |
| `clip_b16_ln` | CLIP ViT-B/16 (LN-Tuning) | 85,803,269 | 43,781 | **0.0510%** | 否 | 否 | 6 | 190 KB |
| `gend_b16_nosym` | CLIP ViT-B/16 (GenD) | 85,803,269 | 43,781 | **0.0510%** | 是 | 否 | 6 | 190 KB |
| **`gend_b16_sym` (端侧主力)** | CLIP ViT-B/16 (GenD) | 85,803,269 | 43,781 | **0.0510%** | 是 | **是** | 8 | **190 KB** *(ONNX 335 MB 外置)* |
| **`gend_l14_sym` (云端高精)** | CLIP ViT-L/14 (GenD) | 303,184,901 | 107,525 | **0.0355%** | 是 | **是** | 8 | **454 KB** |

### 3.2 路径二（Stage 3 & Stage 4）：`TrackTempoNet` 时序定位、身份融合与统计校准（`src/models/track_tempo.py`、`train/train_track_tempo.py`、`eval/calibrate_stage4.py`）

- **逐帧输入（80 维）**：① 鉴伪流（70 维）：`64` 维线性投影伪造表征 $\tilde{z}_t$ + `2` 维静态二分类 logits + `3` 维静态篡改类型 logits + `1` 维一阶特征差分 $\|\tilde{z}_t - \tilde{z}_{t-1}\|_2$，经画质门控 $g_t = \sigma(\text{MLP}(q_t))$ 逐帧加权；② 身份与画质辅助流（10 维）：`4` 维身份信号 `[s_id_mean, s_id_max, has_ref, 1-cos(e_t, e_{t-1})]`（训练期施加 **50% Reference Dropout**）+ `6` 维几何画质向量 $q_t$。
- **混合训练样本构成（每轮 4,800 条轨迹，max_len=96）**：35% `Google DFD` 跨场景四象限配对（含 50% 同人跨场景与 50% 异人负配对）+ 30% `FF++ train` 同源在线 5 帧余弦平滑局部混剪 + 35% `FF++ train` 纯真/纯假/背景路人轨迹（背景路人标签强制为 `0`）。
- **多任务时序损失与优化**：AdamW (`lr=8e-4 → 5e-5` 余弦退火, `wd=1e-4`, `12` epochs, `batch_size=32`)：
  $$\mathcal{L}_{\text{Tempo}} = \mathcal{L}_{\text{BCE}} + 0.5\,\mathcal{L}_{\text{Dice}} + 0.05\,\mathcal{L}_{\text{BoundaryTV}} + 0.3\,\mathcal{L}_{\text{id}} + 0.2\,\mathcal{L}_{\text{type}}$$
- **Stage 4 校准参数（`models/calibration/calibration_params.json`）**：在 `FF++ spliced val` + `DFD val (actors 15..18)` 上独立标定：$T_{\text{fake}} = 3.50179$（ECE `0.08527 → 0.07831`）、$T_{\text{id}} = 0.78819$、严格档 (`1% FPR`) $\tau_{\text{high}} = 0.9167$、均衡档 (`5% FPR`) $\tau_{\text{high}} = 0.5274$、迟滞比例 `0.65`、最短持续 `0.50s`、合并间隙 `0.30s`、身份匹配学习阈值 $\tau_{\text{id}} = 0.3200$、拒判门槛 `min_side < 48.0 px` 或 $g_t < 0.25$。

| 变体名 (`models/track_tempo/`) | 序列主干 | 画质门控 $q_t$ | 帧间差分 | 最优 Epoch | 验证帧 F1 | 验证身份 AUROC | 综合选优分 (`0.6·F1+0.4·AUC`) | 权重体积 |
| --- | --- | :---: | :---: | ---: | ---: | ---: | ---: | ---: |
| **`bigru_full` (主力)** | 2-Layer BiGRU (`hidden=64`) | 是 | 是 | 6 | 0.8150 | **0.9785** | 0.8804 | 896 KB |
| `tcn_full` | 3-Layer Dilated 1D-TCN (`d=1,2,4`) | 是 | 是 | 8 | **0.8538** | 0.9709 | **0.9007** | 1.44 MB |
| `transformer_full` | 2-Layer Transformer (`d=128, h=4`) | 是 | 是 | 7 | 0.8432 | 0.9728 | 0.8950 | 1.32 MB |
| `bigru_no_qgate` | 2-Layer BiGRU | **否** | 是 | 3 | 0.8393 | 0.9447 | 0.8815 | 896 KB |
| `bigru_no_diff` | 2-Layer BiGRU | 是 | **否** | 3 | 0.8296 | 0.9755 | 0.8880 | 896 KB |

---

## 四、Baseline 0 痛点解决实测与实验 1～5 全部结果表

### 4.1 Baseline 0 四大硬伤端到端修复对比
| 评测痛点维度 | Baseline 0 (`YuNet + B4`) 实测 | FaceGuard (`GenD + TrackTempoNet`, `balanced_5pct`) 实测 | 来源验证 |
| --- | --- | --- | --- |
| 1. 真片高频闪烁误报 (`original 599`) | 误报 **`146/398 (36.7%)`**，跳变 `88` 次 | 误报 **`0.0%`**，跳变 **`0.00 Flips/min`**（轨迹均值 `0.127`） | `test_baseline0_pain_points_resolved` & `exp2` (全集 `40.44 → 1.48 Flips/min`) |
| 2. 多人背景路人误报 (`585_599`, 目标 `599`) | 背景真实侧脸近乎全误报（`original 585` 背景 FPR `94.7%`） | 目标前景准确🔴告警 (`0.934`, `[0.0–11.9s]`)；2 条路人轨迹均 ⚪ `UNRELATED_REAL` (`0.054` / `0.086`) | `outputs/presets/case_1/report_balanced_5pct.json` |
| 3. 未见高保真换脸漏检 (`FaceShifter 599_585`) | 漏检 **`115/398 (28.9%)`**，跨库 AUROC 仅 `63.76%` | 稳定🔴告警（`track_fake_prob = 0.842`）；`GenD-L/14` 跨方法 AUROC 达 **`86.24%`** (`+22.48%`) | `outputs/presets/case_3/report_balanced_5pct.json` & `exp1` |
| 4. 局部混剪时段 `[t_start, t_end]` 定位 (`Case 2`) | 无时序定位与身份维权能力 | 在 `42.12s` 视频中定位 **`[8.60s, 11.08s]`**（真值 `[8.60s, 11.04s]`），**`tIoU = 0.984`** (`0.917`) | `outputs/presets/case_2/report_balanced_5pct.json` |

### 4.2 实验 1：静态视觉主干跨库泛化（视频级 AUROC %，1000× Bootstrap 95% CI）
| 模型变体 | FF++ Test (`700`) | FaceShifter (`280`) | DFD Test-10 Actors (`497`) | Celeb-DF-v2 (`518`) |
| --- | ---: | ---: | ---: | ---: |
| Baseline 0 (`B4`) | 98.40% [97.52, 99.09] | 63.76% [56.94, 70.26] | 86.79% [83.31, 90.47] | 81.62% [77.77, 85.30] |
| CLIP B/16 Linear Probe | 92.01% [89.63, 94.20] | 80.76% [75.63, 85.47] | 85.92% [82.59, 89.09] | 76.23% [71.66, 80.50] |
| CLIP B/16 LoRA (`r=1`) | **99.00%** [98.26, 99.54] | 79.06% [73.45, 84.13] | 94.91% [93.00, 96.67] | 77.30% [73.10, 81.54] |
| CLIP B/16 LN-Tuning | 98.80% [98.00, 99.39] | 83.11% [78.35, 87.35] | 96.09% [94.38, 97.57] | 82.86% [79.38, 86.20] |
| GenD-CLIP B/16 (w/o Sym-Deg) | 98.71% [97.97, 99.27] | 82.09% [76.92, 86.73] | 95.51% [93.67, 96.99] | 81.65% [77.79, 85.38] |
| **GenD-CLIP B/16 (+Sym-Deg, 端侧部署)** | 97.05% [95.73, 98.09] | 78.38% [72.92, 83.35] | 94.54% [92.49, 96.31] | **86.90%** [83.63, 90.21] |
| **GenD-CLIP L/14 (+Sym-Deg, 云端冲榜)** | 98.43% [97.55, 99.12] | **86.24%** [82.01, 90.35] | **96.45%** [94.82, 97.85] | **94.89%** [93.28, 96.50] |

*(细分 FF++ 伪造方法：`GenD-CLIP L/14` 在 `DF / F2F / FS / NT` 上 AUROC 分别为 `99.84% / 99.26% / 98.78% / 95.84%`；`B/16 + Sym-Deg` 在 `Celeb-DF-v2` 较无对称降质提升 `+5.25%`。)*

### 4.3 实验 2：时序局部混剪定位与频闪/路人抑制消融（FF++ Test 115 段混剪 + 140 纯真 + 157 背景轨）
| 方法 / 消融配置 | 段级 AP@tIoU=0.3 | 段级 AP@tIoU=0.5 | 段级 AP@tIoU=0.75 | 帧级 F1 | 真片频闪 (`Flips/min`) | 纯真帧 FPR | 多人背景 `BG-FPR` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GenD-CLIP 单帧 (无平滑) | 74.91% | 65.36% | 52.82% | 72.71% | 40.44 | 6.70% | 13.62% |
| GenD-CLIP + EMA 平滑 | **82.89%** | **72.25%** | 47.13% | 74.76% | 7.84 | 4.25% | 12.90% |
| **TrackTempoNet-BiGRU (Ours 主力)** | 81.55% | 67.56% | **60.88%** | 80.00% | **1.48** | 4.02% | **5.91%** |
| **TrackTempoNet-1D-TCN** | 80.16% | 68.83% | 59.34% | **82.59%** | 3.55 | **3.41%** | 6.09% |
| TrackTempoNet-Transformer | 82.06% | 66.55% | 60.61% | 81.12% | 21.60 | 4.87% | 7.17% |
| 消融：BiGRU (w/o 画质门控 $q_t$) | 79.99% | 63.64% | 55.13% | 80.81% | 4.46 | 3.67% | 7.07% |
| 消融：BiGRU (w/o 帧间差分) | 81.71% | 65.87% | 54.68% | 80.29% | 7.16 | 5.66% | 8.81% |

### 4.4 实验 3：定向肖像维权四象限端到端评测（1000× Bootstrap 95% CI）
- **`dfd_test10`（10 名未见测试演员跨场景 `866` 组配对；无参考照通用 AUROC = `96.23%`）**：
  - `仅身份` Macro-F1 `26.10%` | `仅伪造` `26.58%` | `硬规则 AND (Cos>0.6 & P>0.5)` `49.97%` | **`TrackTempoNet 有监督融合`** **`75.04% [71.43, 78.27]`**（Q2 告警 AUROC **`87.27%`**，提升 `+25.07%` Macro-F1）；
- **`celebdf_cross_interview`（零样本明星跨访谈 `966` 组配对；无参考照通用 AUROC = `90.27%`）**：
  - `仅身份` Macro-F1 `29.21%` | `仅伪造` `20.80%` | `硬规则 AND (Cos>0.6 & P>0.5)` `45.86%` | **`TrackTempoNet 有监督融合`** **`77.44% [74.71, 80.03]`**（Q2 告警 AUROC **`97.93% [97.16, 98.67]`**，`TPR@FPR=5% = 87.65%`）。

### 4.5 实验 4：校准、Risk-Coverage 拒判与压缩降质鲁棒性（Celeb-DF-v2 518 测试集 AUROC %）
- **校准与拒判**：$T_{\text{fake}} = 3.5018$ 使 ECE 由 `0.08527` 降至 `0.07831`；低清 `<48 px` 拒判 AURC = `0.28975`（覆盖率 `95.38%`）。
- **社交压缩/模糊/低分辨率退化对比**：

| 降质条件 (`Celeb-DF-v2 518`) | 干净原图 | Blur $\sigma=2.0$ | Blur $\sigma=3.0$ | JPEG $Q=40$ | JPEG $Q=20$ | Resize `64×64` | Resize `48×48` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Baseline 0 (B4)` | 81.62% | 69.09% | 54.75% | 75.02% | 69.62% | 65.49% | 60.42% |
| **`GenD-CLIP B/16 (+Sym)`** | **86.90%** | **73.11%** | **66.68%** | **75.19%** | 68.70% | **78.28%** | **74.92%** |
| **`GenD-CLIP L/14 (+Sym)`** | **94.89%** | **86.29%** | **78.86%** | **88.93%** | **77.20%** | **86.40%** | **81.66%** |

### 4.6 实验 5：误差归因边界与域外评测接口
- 在 `FF++ Test + FaceShifter + Celeb-DF-v2` 共 `1,358` 条主轨迹上，`Deepfakes / FaceSwap / Face2Face` 误判率分别为 `0.71% / 2.86% / 4.29%`；主要难点边界集中在极微弱唇动重演 `NeuralTextures`（`21.43%` 误判率）、未见方法 `FaceShifter` 严格高阈值下的低分数高保真样本及 `Celeb-DF-v2` 暗光模糊极端样本（详情见 `outputs/exp5_ood_error_analysis/error_analysis.json` 与图 5）。

---

## 五、文件结构与审核复核路径索引

| 审核内容 | 关键文件路径 / 启动指令 |
| --- | --- |
| 核心数据结构与业务五态 | `src/schemas.py`, `src/config.py`, `src/env_config.py` |
| Stage 1 多人脸感知、双对齐、6 维画质与追踪 | `src/perception/{detector.py,align.py,quality.py,arcface.py,tracker.py}` |
| Stage 2A `GenD-CLIP` & 注意力热力图 | `src/models/{gend_clip.py,explain.py}` |
| Stage 3 `TrackTempoNet` & 参考照 Dropout | `src/models/track_tempo.py` |
| Stage 4 校准、迟滞区间解码与五态判决 | `src/calibration/{calibrator.py,decision.py}` |
| 端到端 CPU/ONNX 推理与简洁视频渲染 | `src/pipeline.py`, `src/render.py` |
| 零泄露数据集划分 & 云端/本地训练脚本 | `data_tools/splits.py`, `train/cloud_*.py`, `train/train_track_tempo.py` |
| 5 组实验评测、图表脚本与汇总报告 | `eval/{calibrate_stage4.py,run_exp1_report.py,run_exp2_temporal.py,run_exp3_quadrant.py,run_exp4_calibration_robustness.py,run_exp5_error_analysis.py,generate_results_md.py}`, `outputs/RESULTS.md` |
| 5 张 300-DPI 科研图表（已随仓库提交） | `outputs/figures/fig{1..5}_*.{png,pdf}` |
| 自训轻量模型增量权重（已随仓库提交） | `models/gend_clip/*_delta.pt` (`18~712 KB`), `models/track_tempo/*.pt` (`0.9~1.44 MB`), `models/calibration/calibration_params.json` |
| 本地交互工作台（含 4 预设视频 & 20 明星底库） | `D:\conda_envs\faceguard\python.exe -m app.workbench`（打开 `http://127.0.0.1:7860`） |
| 域外自制集批量命令行评测接口 | `D:\conda_envs\faceguard\python.exe -m eval.eval_custom_ood --videos-dir <目录> --refs-dir <可选参考照>` |
| 全部单元测试与端到端回归测试 | `D:\conda_envs\faceguard\python.exe -m pytest tests/ --basetemp=D:\tmp\pytest_tmp -v` |
| Google Drive 全量备份（含 `99.8 GB` 原始人脸缓存） | `/MyDrive/FaceGuard_DL_Backup_20261212/BACKUP_MANIFEST.json`（`8` 卷 `.tar`，共 `29,122` 文件 / `101.793 GB`） |
| 通宵执行账本与 Colab 计费明细 | `docs/OVERNIGHT_PROGRESS.md` |
