# FaceGuard — 面向特定人物肖像侵权检测与时段定位的视频鉴伪系统

> **给组员的阅读入口**：本仓库完整保留了基线诊断（`Baseline 0`）与升级后的四阶段深度学习系统（`FaceGuard`）的全部源码、训练/评测脚本、5 组定量实验报告与科研图表。**无需配置复杂环境即可直接审阅全部方法设计与实验结论**；如果需要运行可视化工作台或做本地视频测试，按下方「快速上手指南」拉取轻量化补充包即可。

---

## 一、研究问题与五态业务输出（对标 `docs/老师要求.md`）

### 一句话研究问题
> 给定受保护人物的 1～3 张真实参考照与一段待核查视频（含多人同框、画质退化或局部片段剪辑），如何以**跨帧人脸轨迹（Tracklet）**为单元，联合参数高效微调的视觉鉴伪主干（`GenD-CLIP`）与画质门控时序融合网络（`TrackTempoNet`），在抑制真实视频频闪与背景路人误报的同时，准确识别针对该人物的 AI 换脸/篡改行为并定位可疑时间段 `[t_start, t_end]`？

### 双模式兼容（50% Reference Dropout）
第二级 `TrackTempoNet` 在训练期对身份特征通道 `[s_id_mean, s_id_max, has_ref]` 施加 `p = 0.50` 的随机置零：
- **定向肖像维权模式（上传 1～3 张参考照）**：精准锁定目标人物，隔离画面中的无关路人与非目标伪造；
- **全员通用多脸鉴伪模式（不传参考照）**：同一套模型权重自动切换为全员多脸鉴伪，框出画面中每一张清晰人脸的真伪与风险区间。

### 业务五态输出矩阵（以人脸轨迹 Tracklet 为单元）
| 业务状态 | 触发条件 | 视频标注与处理策略 |
| :--- | :--- | :--- |
| 🟢 **本人·真实出镜** (`TARGET_REAL`) | 匹配参考照 (`P_id ≥ 0.32`) 且伪造风险低 | 绿框安全放行 |
| 🔴 **肖像侵权告警** (`TARGET_FORGERY_ALERT`) | 匹配参考照 且 检出伪造风险/区间 | 粗红框高亮 + 输出 `[t_start, t_end]` + 区分换脸冒用 / 表情篡改 |
| ⚪ **无关人物** (`UNRELATED_REAL`) | 不匹配参考照 且 伪造风险低 | 细灰框静默弱化，消除多人背景误报 |
| 🟠 **非目标人物伪造** (`NON_TARGET_FORGERY`) | 不匹配参考照 且 伪造风险高 | 定向模式隔离不报本人误警；Tab 2 支持 `1:N` 人物库溯源 |
| ⚪/🟡 **低清免强判** (`LOW_QUALITY_SKIP / REVIEW`) | `min_side < 48 px` 或画质门控 `g_t < 0.25` 占比 `≥ 70%` | 低质低风险灰框静默略过，低质高风险标黄存疑复核 |

---

## 二、四阶段系统架构通俗总览

系统在原封不动保留 `Baseline 0`（`YuNet + EfficientNet-B4`，位于 `scripts/` 与 `outputs/yunet_*`）的基础上，构建了四阶段引擎（`src/`）：

1. **Stage 1：多人脸感知与跨帧追踪 (`src/perception/`)**
   - `YuNet` 检测每帧人脸框与 5 点关键点；
   - 通过 5 点相似变换同步导出两张对齐脸：**`112×112`**（供 `ArcFace` 提身份特征）与 **`224×224` `1.3×` 外扩**（保留发际线与下颌拼接边缘，供鉴伪主干）；
   - 计算 **6 维几何画质向量 $q_t$**（面积占比、检测置信度、Laplacian 清晰度、5 点偏航不对称度、对齐残差、帧间速度）；
   - 使用 `IoU + ArcFace 外观余弦` 匈牙利匹配串联为连贯的人脸轨迹（Tracklet）。
2. **Stage 2A：静态鉴伪主干 `GenD-CLIP` (`src/models/gend_clip.py`, `train/cloud_train_gend.py`)**
   - 借鉴 WACV 2026 `GenD` 范式，冻结 >99.9% 的预训练 `CLIP ViT` 参数，**仅解冻全部 `LayerNorm` 仿射参数 $(\gamma, \beta)$ 与分类线性头**（端侧版 `ViT-B/16` 可训比例 `0.0510%` / `190 KB`；云端冲榜版 `ViT-L/14` 可训比例 `0.0355%` / `454 KB`）；
   - 引入 **同源配对采样（Paired Batching）**、L2 超球面度量损失（`CE + 0.1 Align + 0.5 Uniform + 0.2 Type-CE`）、**对称降质增强（`PairedSymmetricAugmentor`）** 与 **`Google DFD` 跨库监控早停**；
   - 推理时支持 `ViT-B/16` ONNX 加速与基于梯度/注意力的伪造区域空间热力图（`src/models/explain.py`）。
3. **Stage 2B & Stage 3：身份比对与画质门控时序网络 `TrackTempoNet` (`src/models/track_tempo.py`, `train/train_track_tempo.py`)**
   - 逐帧聚合 `80` 维特征：鉴伪流（`64` 维投影伪造表征 + `2` 维真假 logits + `3` 维类型 logits + `1` 维帧间特征差分，经画质门控 $g_t = \sigma(\text{MLP}(q_t))$ 逐帧加权）+ 身份与画质辅助流（`4` 维身份信号 + `6` 维 $q_t$）；
   - 对比 `2-Layer BiGRU`（主力）vs `3-Layer Dilated 1D-TCN` vs `2-Layer Transformer` 及特征消融，联合优化 `BCE + 0.5 Dice + 0.05 Boundary-Aware TV + 0.3 ID + 0.2 Type`。
4. **Stage 4：统计校准与五态裁决 (`src/calibration/`)**
   - 独立验证集 **Temperature Scaling** 概率校准（$T_{\text{fake}} = 3.5018$，ECE `0.08527 → 0.07831`）；
   - **Neyman-Pearson 受控误报阈值**（严格 `1% FPR`: `0.9167`；均衡 `5% FPR`: `0.5274`）与有监督学习身份阈值（`tau_id = 0.3200`，取代硬设 `cos > 0.6`）；
   - `<48 px` 低清免强判拒判（Abstain）+ 双阈值迟滞区间解码（最短 `0.5s`、合并间隙 `0.3s`）。

---

## 三、四大数据集分工与零泄露规则（`data_tools/splits.py`）

| 数据集 | 规模与用途 | 零泄露划分规则 | 身份映射 (`A_B`) |
| :--- | :--- | :--- | :--- |
| **FaceForensics++ (`c23`)** | 1,000 原片 + 4,000 伪造 (`DF / F2F / FS / NT`)，官方 `720 / 140 / 140` | `GenD-CLIP` 唯一训练集；`TrackTempoNet` 用于路人抑制与局部混剪；**绝不用 FF++ 同视频训身份匹配** | `DF/FS` 为换脸冒用（受害者 `B`）；`F2F/NT` 为表情重演（受害者 `A`） |
| **FF++ 局部混剪集** | 5 帧余弦过渡真-假-真像素混剪：`val 65` 段、`test 115` 段 + `Case 2 (42.12s)` | 严格出自对应 `val / test` split，零跨集泄露 | 仅篡改中心时段 `[t_start, t_end]` 为正例 |
| **FF++ FaceShifter (`c23`)** | 测试集 `140` 对真假视频 | **0 帧参与任何训练/校准**，纯测未见高保真算法泛化 | 换脸冒用（受害者 `B`） |
| **Google DFD (`c23`)** | 28 演员 × 16 场景（`363` 真 + `3,068` 假） | 按演员严格切分：`01..14` 训融合、`15..18` 校准、`19..28` 盲测；**参考照与待测视频场景 `scene` 必须不同** | `A_B__scene` → 受害者 `B` |
| **Celeb-DF-v2** | 官方 `518` 测试集 + `966` 组跨访谈配对 | **0 帧参与任何训练/校准**；参考照强制取自同一明星的**不同访谈视频** | `idA_idB_xxxx` → 受害者 `idB` |

> **为什么静态主干只在 `FF++ train` 上训练？** 为了遵守深度伪造检测的**跨库零样本评测协议**：`GenD-CLIP` 只见 `FF++`，才能客观证明其在未见算法（`FaceShifter`）和未见数据集（`DFD`、`Celeb-DF-v2`）上的真实泛化能力；第二级 `TrackTempoNet` 再用 `DFD (01..14)` 学习跨场景身份融合。

---

## 四、5 组核心实验结果速览

> 完整数据表、1000× Bootstrap 95% 置信区间与细节详见 **[5 组实验完整汇总报告 (outputs/RESULTS.md)](outputs/RESULTS.md)** 与 **[方法与实验审核总览 (docs/EXPERIMENT_AUDIT_GUIDE.md)](docs/EXPERIMENT_AUDIT_GUIDE.md)**。

- **实验 1（静态主干消融与跨库泛化，视频级 AUROC）**：
  - `GenD-CLIP L/14 (+Sym-Deg)`：在未见算法 `FaceShifter` 达 **`86.24%`**（Baseline 0 `B4` 为 `63.76%`）、`DFD Test-10` 达 **`96.45%`**、零样本 `Celeb-DF-v2 (518)` 达 **`94.89%`**（`B4` 为 `81.62%`）；
  - 端侧部署版 `GenD-CLIP B/16 (+Sym-Deg)`：在 `Celeb-DF-v2 (518)` 达 **`86.90%`**、`DFD Test-10` 达 **`94.54%`**。
- **实验 2（时序局部定位、抗频闪与路人抑制）**：
  - `TrackTempoNet-BiGRU` 将真片频闪从单帧 `40.44 Flips/min` 降至 **`1.48`**（`original 599` 样例误报 `36.7% → 0.0%`），多人背景路人误报 `BG-FPR` 从 `13.62%` 降至 **`5.91%`**，严格定位 `AP@tIoU=0.75` 达 **`60.88%`**（`EMA` 平滑仅为 `47.13%`）。
- **实验 3（定向肖像维权四象限端到端评测）**：
  - 相比硬规则拼接 `Cos>0.6 & P>0.5`，`TrackTempoNet` 在 `DFD Test-10` 将四象限 `Macro-F1` 从 `49.97%` 提升至 **`75.04%`**；在 `Celeb-DF-v2` 跨访谈集上从 `45.86%` 提升至 **`77.44%`**（Q2 侵权告警 AUROC **`97.93%`**，`TPR@FPR=5% = 87.65%`）。
- **实验 4（统计校准、低清拒判与压缩鲁棒性）**：
  - 温度缩放校准（$T_{\text{fake}} = 3.5018$）降低 ECE；在强退化 `Resize 48×48` 上，`GenD-B/16` (`74.92%`) 与 `GenD-L/14` (`81.66%`) 显著稳于 `B4` (`60.42%`)。
- **实验 5（误差归因与域外评测接口）**：
  - 汇总 `1,358` 条测试主轨迹误差边界，并提供命令行脚本 `eval/eval_custom_ood.py` 供评测新录制视频。

---

## 五、人工审核重点提示（已自查的 6 条关键细节 / 答辩易问点）

审阅项目时，以下 6 点最值得核对清楚，避免理解或答辩口径偏差：

1. **端云版本区分（`ViT-L/14` vs `ViT-B/16`）**：实验 1 中 `Celeb-DF-v2 94.89%` 是云端高精版 **`ViT-L/14`** 的指标；而 Stage 3 `TrackTempoNet`、实验 2～5、预设案例以及本地 CPU 推理全部基于端侧版 **`ViT-B/16`**（`z_dim=768`，`FaceShifter` AUROC 为 `78.38%`，这也是实验 5 中 `FaceShifter` 在 `balanced_5pct` 下漏检率为 `57.86%` 的原因）。
2. **实验 1 中 `B/16` 的对称降质权衡**：在较小容量的 `ViT-B/16` 上，加入强降质增强（`+Sym-Deg`）会使高清同域 `FF++` 微降（`98.71% → 97.05%`），但换来零样本真实压缩库 `Celeb-DF-v2` 大涨 `+5.25%`（`81.65% → 86.90%`）；而在大容量 `ViT-L/14` 上实现了高清与低清跨库双赢。
3. **实验 2 中 `EMA` vs `BiGRU` 对比**：`EMA` 在宽松指标 `AP@tIoU=0.5` 上因拖尾勉强占优（`72.25% vs 67.56%`），但严格定位 `AP@tIoU=0.75` 暴跌至 `47.13%`（`BiGRU` 为 `60.88%`），且 `BiGRU` 在帧 F1（`80.00%`）、真片频闪（`1.48` vs `7.84`）和路人抑制（`5.91%` vs `12.90%`）上全面胜出。（注：实验中仅主力 `bigru_full` 使用了校准温度 $T=3.5018$ 与 $\tau=0.5274$，其余消融变体使用默认 $\tau=0.50$。）
4. **实验 3 中 `DFD` 的 `TPR@FPR=1%` 与离散 CI**：为召回换脸后相似度偏低的脸，标定出的 `tau_id=0.32` 偏宽松，`dfd_test10` 上存在 `55/333` 条非目标假脸（Q4）误判入本人告警（Q2），使严格 `1% FPR` 档召回为 `7.81%`；此外 `forgery_only` 因大量样本并列高分出现离散 ROC 台阶跳跃，导致其点估计偶发低于 Bootstrap CI 下界。
5. **实验 4 `<48px` 拒判与 Risk-Coverage 现象**：在 `FF++ Test + FaceShifter` 混合测试集上，过滤 `<48px` 帧后覆盖率保留 `95.38%`，选择性错误率由 `20.66%` 微升至 `21.29%`，主要因为测试集包含大量未见 `FaceShifter` 的高清正脸过自信漏检（而 `<48px` 滤掉的多为低清背景真脸）。该机制在工程上的核心价值是**阻断低清小脸误报（BG-FPR）**，而非解决域外高保真算法语义偏移。
6. **混剪实现差异**：`TrackTempoNet` 训练期的 30% 在线局部混剪在特征空间对 `.npz` 做 5 帧余弦插值以高效构造任意起止点；而验证集（65 段）、测试集（115 段）和 `Case 2` 均为真实视频像素级无缝拼接后再完整过检测与特征提取。

---

## 六、推荐通读代码顺序

1. **看数据与业务契约**：[src/schemas.py](src/schemas.py) → [data_tools/splits.py](data_tools/splits.py)
2. **看静态模型一（`GenD-CLIP`）**：[src/models/gend_clip.py](src/models/gend_clip.py) → [train/cloud_train_gend.py](train/cloud_train_gend.py)
3. **看时序模型二（`TrackTempoNet`）**：[src/models/track_tempo.py](src/models/track_tempo.py) → [train/train_track_tempo.py](train/train_track_tempo.py)
4. **看校准与五态决策**：[eval/calibrate_stage4.py](eval/calibrate_stage4.py) → [src/calibration/decision.py](src/calibration/decision.py)
5. **看端到端推理与界面**：[src/pipeline.py](src/pipeline.py) → [app/workbench.py](app/workbench.py)
6. **看评测与图表生成**：`eval/run_exp1_report.py` ～ `eval/run_exp5_error_analysis.py`

---

## 七、快速上手指南（跨平台）

### 方式 A：零环境直接审阅效果（推荐先看）
如果你只想先看模型到底做成什么样、直观审核 4 个典型实战案例：
1. 获取群/网盘分享的 **`01_FaceGuard_Demo_Preview.zip`**（约 `30 MB`）；
2. 解压后可直接用浏览器打开任意 `outputs/presets/case_*/report_balanced_5pct.html`（含结论卡片、对比曲线、热力图）或播放 `annotated_balanced_5pct.mp4`；
3. 若将解压出来的 `outputs/` 目录合并放到本仓库根目录，也可直接跑工作台秒开预设案例。

### 方式 B：本地运行双 Tab Gradio 工作台 / 评测自定义视频
1. **安装 Python 依赖**（建议使用 Python `3.10` / `3.11`）：
   ```bash
   pip install -r requirements.txt
   ```
   *(可选：若系统安装 `ffmpeg`，渲染输出视频将自动转为浏览器兼容性更好的 H.264 编码。)*
2. **放入运行权重与溯源人物库**：获取 **`02_FaceGuard_Runtime_Weights_and_Gallery.zip`**（约 `494 MB`），直接解压合并到仓库根目录，确保以下文件到位：
   - `models/arcface/w600k_r50.onnx`（174 MB，ArcFace 身份编码器）
   - `models/gend_clip/gend_vit_b16.onnx`（343 MB，端侧 `GenD-CLIP B/16` ONNX 推理权重）
   - `gallery/<人物名>/*.jpg`（20 位测试明星参考照，支持 Tab 2 `1:N` 溯源，也可放入新照片热加载）
3. **启动工作台或运行测试**：
   ```bash
   # 启动双 Tab Gradio 工作台（浏览器打开 http://127.0.0.1:7860）
   python -m app.workbench

   # 批量评测自定义视频目录（可选）
   python -m eval.eval_custom_ood --videos-dir path/to/videos --refs-dir path/to/refs

   # 运行单元测试与回归测试（需已放入补充包及 FF++ 样例）
   python -m pytest tests/ -v
   ```

### 权重与数据集说明（哪些在 Git 仓库里，哪些在补充包里）
| 文件 / 目录 | 位置 | 体积 | 用途与说明 |
| :--- | :--- | ---: | :--- |
| `models/gend_clip/*_delta.pt` | **Git 仓库已自带** | 1.9 MB | 6 个实验 1 变体的 `LayerNorm + Head` 增量权重 |
| `models/track_tempo/*.pt` | **Git 仓库已自带** | 5.4 MB | 5 个 `TrackTempoNet` 时序融合与消融权重 |
| `models/calibration/calibration_params.json` | **Git 仓库已自带** | 1 KB | Stage 4 校准温度、Neyman-Pearson 阈值配置 |
| `models/yunet/face_detection_yunet_2023mar.onnx` | **Git 仓库已自带** | 233 KB | YuNet 轻量化人脸检测模型 |
| `w600k_r50.onnx` & `gend_vit_b16.onnx` & `gallery/` | **补充包 `02` 提供** | ~494 MB | 本地完整运行 Gradio 工作台与推理新视频必需 |
| `models/deepfakebench_b4/effnb4_best.pth` | 按需脚本拉取 | 71 MB | 仅重跑 Baseline 0 对比时需运行 `python scripts/fetch_b4_weights.py` |
| 全量 `.npz` 轨迹缓存 / 原始人脸裁剪图 | 未随包分发 | 1.24 GB / 99.8 GB | 仅修改网络重训模型或重跑实验 2～5 时需要（已云端备份） |

---

## 八、仓库目录总览

| 目录 | 内容说明 |
| :--- | :--- |
| [src/](src/) | FaceGuard 四阶段核心引擎（感知追踪、`GenD-CLIP`、`TrackTempoNet`、校准裁决、渲染与推理管线） |
| [train/](train/) | Colab GPU 静态主干训练与流水线（`cloud_*.py`）及本地 `TrackTempoNet` 训练（`train_track_tempo.py`） |
| [eval/](eval/) | Stage 4 校准、实验 1～5 评测与 300-DPI 图表生成、域外 OOD 评测接口 (`eval_custom_ood.py`) |
| [app/](app/) | 双 Tab Gradio 可交互工作台 (`app/workbench.py`) |
| [data_tools/](data_tools/) | 零泄露数据集切分与身份映射 (`splits.py`)、预设案例渲染 (`render_presets.py`)、Colab 调度工具 |
| [tests/](tests/) | Phase 1 基础模块单测与 Phase 4 端到端回归测试 |
| [models/](models/) | 自训增量权重、时序模型权重、校准参数与模型说明 |
| [outputs/](outputs/) | 实验 1～5 定量 JSON、[RESULTS.md](outputs/RESULTS.md)、`figures/` 300-DPI 科研图表及 Baseline 0 产物 |
| [docs/](docs/) | [老师要求.md](docs/老师要求.md)、参考论文、[EXPERIMENT_AUDIT_GUIDE.md](docs/EXPERIMENT_AUDIT_GUIDE.md)、[OVERNIGHT_PROGRESS.md](docs/OVERNIGHT_PROGRESS.md) |
| [scripts/](scripts/) | Baseline 0 原始脚本（原样保留）+ `colab_cli.sh` |
