# 面向肖像维权的 AI 视频鉴别与换脸定位系统（FaceGuard + DefakerOne2 双分支级联 V2）

> **给评委与组员的阅读入口**：本仓库将 `FaceGuard`（实拍局部换脸鉴伪、跨帧轨迹时序定位与特定人物肖像维权）与组员姜承昊的 `ai-video-detection-lab`（`DefakerOne2` 全生成 AIGC 视频路由 + 滑窗复检）深度融合为统一肖像维权筛查系统，完整保留 `Baseline 0` 对照，并交付 **7 组可复现实验报告、端云双档 (`Edge B/16 INT8` + `Cloud L/14`) 正式模型权重及 3-Tab 交互工作台**。

---

## 零、项目主线 Storyline 导读（供组员吃透逻辑与构思汇报 PPT）

> **汇报切忌堆砌所有测试变体与消融细节**。推荐按下面 3 段主线逻辑讲透**最终选定的正式系统**，其余实验作为支撑一两句带过即可：
> 1. **问题切入（为什么要把两个人的系统合并成双分支级联？）**：
>    现实中的视频肖像侵权分为两类**互为盲区**的形态——
>    - **形态一：AI 全画面原生生成视频**（Sora / Kling / AI MV 等）：整幅画面连人带背景一起生成，脸上没有局部贴脸拼接缝，只盯人脸局部特征容易漏检；
>    - **形态二：实拍视频局部换脸/表情篡改**：真实拍摄底片里只把中间几秒的某张脸替换掉，大片真实背景会稀释整帧大模型分数，且存在多人同框路人干扰、必须精确框出“假在几分几秒”。
> 2. **正式方案主线（三步级联，每步只做自己最擅长的事）**：
>    - **Step 1 目标人脸召回**（`YuNet + ArcFace`，零训练）：用 1～3 张受保护人物参考照快速扫帧，先筛除压根不含目标人物的视频；
>    - **Step 2 Branch A · 姜承昊 `DefakerOne2` 全生成路由**（`Qwen3.5-2B`，零训练零样本）：对整幅画面按 `2 FPS` 抽帧 + `8s/2s` 滑窗检测，抓出“全生成 AI 侵权”并直接告警拦截；
>    - **Step 3 Branch B · 潘羽 `FaceGuard` 实拍四阶法医**（仅接手被放行的实拍视频）：先用多脸追踪解耦路人（`B1`）→ 再用 `GenD-CLIP`（`B2`，仅微调 `<0.05% LayerNorm`）防跨库死记硬背 → 再用自研 `TrackTempoNet`（`B3`，`BiGRU + 6D 画质门控 + 50% 参考照随机丢弃`）压制模糊转头频闪并做定向身份融合 → 最后经 `Stage 4` 统计校准与迟滞解码（`B4`）精确输出篡改时段 `[t_start, t_end]` 与五态结论。
> 3. **汇报篇幅主次建议**：
>    - **主线重点讲**：为什么双分支互补 + 正式架构各组件职责 + **实验 6**（319 段同源视频直接证明级联 `1+1>2`，综合 AUROC **`96.92%`**，`fig6`）+ **实验 1 / 2 / 3 主结果**（零样本跨库 `Celeb-DF-v2` `94.89%`、`TrackTempoNet` 定位与降频闪 `96.3%`、消路人误报 `0.79%` 与定向四象限，`fig1 / fig2 / fig3`）+ **3-Tab 交互演示**；
>    - **一两句话带过作佐证**：内部架构消融（为什么选 `LN-Tuning` 与 `BiGRU+画质门控`，对比权重已归档至 [`models/ablations/`](models/ablations/)）、低清拒判边界分析（实验 4/5）与端侧 `INT8` 压缩至 `84.7 MB`（实验 7，`fig7`）。

---

## 一、正式系统架构：每个组件解决什么问题？（是否训练一目了然）

### 1.1 端到端数据流转（[`src/cascade/unified_pipeline.py`](src/cascade/unified_pipeline.py)）
```text
受保护人物参考照 (1~3张) + 候选视频库
   │
   ▼ [Step 1] 目标人脸快速召回 (YuNet + ArcFace) ──► 未出现目标人物 ──► ⚪ 前置筛除
   │ (召回候选视频)
   ▼ [Step 2 · Branch A] 姜承昊 DefakerOne2 整帧 AIGC 路由 (2 FPS + 8s/2s 滑窗)
   ├── 判定为全画面 AI 生成 ──► 🔴 类型一侵权告警：全生成 AIGC 肖像侵权 (直接拦截)
   │
   ▼ (判定为实拍底片 → 流转进入 Branch B)
   [Step 3 · Branch B] 潘羽 FaceGuard 实拍四阶法医流水线
   ├── B1 感知与轨迹解耦：双尺度对齐 (112认人 / 224验假) + 匈牙利多脸追踪 + 6维画质向量 q_t
   ├── B2 单帧编码 (GenD-CLIP)：冻结99.95%权重仅微调 LayerNorm + L2超球面 + 对称退化增强
   ├── B3 时序融合 (TrackTempoNet)：6D画质门控 BiGRU + 帧差分 + 50%参考照随机丢弃
   └── B4 校准与解码 (Stage 4)：温度缩放 + Neyman-Pearson (1%/5% FPR) + 双阈值迟滞解码 [t_start, t_end]
          │
          ▼ 统一合并输出：两类肖像侵权证据集 + 本人真片放行 + 路人隔离 + 低清待复核
```

### 1.2 正式组件职责与训练状态总表
| 组件位置 | 核心模型 / 算法 | 是否经过训练 | 解决的关键痛点与设计逻辑 |
| :--- | :--- | :---: | :--- |
| **Step 1 目标召回** | `YuNet + ArcFace (w600k_r50)` | **冻结预训练（零训练）** | 5 点相似变换对齐 `112×112` 人脸提取 512 维身份嵌入，先过滤不含受保护人物的视频，省算力 |
| **Branch A 路由（姜承昊）** | `DefakerOne2 preview` (`Qwen3.5-2B`) | **冻结预训练（零训练）** | **不裁剪人脸**，整帧 `2 FPS` + `8s/2s` 滑窗读首词 `Real/Fake` Logits 抓全局 AI 破绽；无独显本机支持预计算滑窗/安全回退 |
| **Branch B · 组件 B1** | `YuNet + ArcFace + 匈牙利匹配 + quality_6d` | **几何与感知算法（零训练）** | 把多人画面拆成独立单人轨迹 Tracklet（互不串人），并逐帧算出面积/清晰度/偏航角/对齐残差/速度等 **6 维画质向量** |
| **Branch B · 组件 B2** | `GenD-CLIP`（端侧 `ViT-B/16` / 云端 `ViT-L/14`） | **✅ 本组自训网络 ①** | 解决传统 CNN 死记硬背旧算法边缘伪影的问题：仅微调 **`<0.05%` 的 `LayerNorm` 与分类头**，超球面特征约束 + 成对对称模糊/JPEG 增强逼模型学通用真伪表征 |
| **Branch B · 组件 B3** | `TrackTempoNet`（`2层双向 BiGRU`） | **✅ 本组自训网络 ②** | 解决单帧遇模糊猛抖、路人干扰及无时段定位的问题：用 **`6D` 画质门控**压低烂画质帧、用帧差分放大闪烁、用 **`50%` 参考照随机丢弃**实现有/无参考照双模式统一 |
| **Branch B · 组件 B4** | `Stage 4` 校准器 + 迟滞解码器 | **验证集统计拟合** | 温度缩放校准虚高概率 + `Neyman-Pearson` 锁定 `5% / 1%` 真片误报率 + 双阈值迟滞解码干净起止时段 `[t_start, t_end]`；`<48px` 小脸主动拒判 |

### 1.3 Branch B 业务五态输出矩阵（以单人轨迹 Tracklet 为单元）
| 业务状态 | 触发条件 | 画面标注与处理策略 |
| :--- | :--- | :--- |
| 🟢 **本人·真实出镜** (`TARGET_REAL`) | 匹配参考照 (`P_id ≥ τ_id`) 且伪造风险低 | 绿框安全放行 |
| 🔴 **肖像侵权告警** (`TARGET_FORGERY_ALERT`) | 匹配参考照 且 检出伪造风险/区间 | 粗红框高亮 + 输出 `[t_start, t_end]` + 区分换脸冒用 / 表情篡改 |
| ⚪ **无关人物** (`UNRELATED_REAL`) | 不匹配参考照 且 伪造风险低 | 细灰框静默弱化，消除多人背景误报 |
| 🟠 **非目标人物伪造** (`NON_TARGET_FORGERY`) | 不匹配参考照 且 伪造风险高 | 定向维权模式隔离不报本人误警；Tab 2 支持 `1:N` 人物库溯源 |
| ⚪/🟡 **低清免强判** (`LOW_QUALITY_SKIP / REVIEW`) | `min_side < 48 px` 或画质门控 `g_t < 0.25` 占比 `≥ 70%` | 低质低风险灰框略过，低质高风险标黄转人工复核 |

---

## 二、数据集全景说明：用于训练还是测试？具体服务哪个组件？

> **三条零泄露铁律（读懂这张表就够了）**：
> 1. **Branch A (`DefakerOne2`) 与 Step 1 全程零训练**：未使用本仓库任何数据做过训练或微调，所有涉及它们的数据集**全部是纯测试用途**；
> 2. **只有 Branch B 的三个环节用到了训练/校准数据，且人物 ID 严格隔离**：
>    - **组件 B2 (`GenD-CLIP`) 唯一训练集**：仅 `FF++ (c23)` 官方 `train` 切分（`720` 源人物 ID）；
>    - **组件 B3 (`TrackTempoNet`) 训练集**：`FF++ train`（含在线合成真-假-真片段学定位）+ `Google DFD` 前 14 名演员（`Actors 01..14` 学跨场景身份匹配）；
>    - **组件 B4 (`Stage 4 校准器`) 验证拟合集**：仅 `FF++ val`（`140` 源 ID + `65` 段验证混剪）+ `DFD` 4 名验证演员（`Actors 15..18`）；
> 3. **其余全部为 0 帧参与训练的纯盲测集**；之所以部分数据集在实验 6 被拿来做**跨分支测试**，是因为**所有测试视频进入级联系统都要先过第一关 Branch A，且需要用同一批样本定量证明“单用任何一方都会漏检另一半”**。

| 数据集与样本规模 | 用途角色（训练 / 验证校准 / 纯测试） | 具体服务的系统组件 | 核心考核目的（含实验 6 交叉评测说明） |
| :--- | :--- | :--- | :--- |
| **GenBuster-200K-mini**<br>(`100` 段：50 真 + 50 AI 生成) | **纯测试（0 训练）** | **Branch A** (`DefakerOne2`) | 检验 Branch A 对通用全画面 AI 生成视频的基础鉴别力（准确率 `100%`，AUROC `1.0000`） |
| **ViF-CoT + B站实战样例**<br>(`100` 段 + 2 部 AI MV + 黄仁勋 GTC 实拍) | **纯测试（0 训练）** | **Branch A** (`DefakerOne2`) 与 Tab 3 级联演示 | 检验网络压缩与长视频下 `8s/2s` 滑窗拦截 AI MV（`0.986 / 0.881`）且不误伤真人实拍（`0.011` 放行至 Branch B） |
| **FilmBench (`Kling V3 / Seedance 2.0`)**<br>(`100` 段全生成人物戏剧) | **纯测试（0 训练）** | **主场测 Branch A** (`DefakerOne2`)；*实验 6 抽 `40` 段交叉喂给 Branch B* | ① 测 Branch A 滑窗复检（召回 `77% → 97%`）；② 实验 6 故意喂给 Branch B 测出召回仅 `32.5%`，**证明为何必须靠 Branch A 前置拦截原生 AI 视频** |
| **FaceForensics++ (`c23` 4类伪造)**<br>(`1,000` 原片 + `4,000` 伪造 `DF/F2F/FS/NT`，按 ID 切分 `720 / 140 / 140`) | **`720 train`: 训练**<br>**`140 val`: 验证与校准**<br>**`140 test`: 纯测试** | **`train` 训组件 B2 (`GenD-CLIP`) & B3 (`TrackTempoNet`)**；**`val` 拟合组件 B4 (`Stage 4`)**；**`test` 测 Branch B** *(实验 6 抽 `40` 真 + `80` 换脸过级联线)* | Branch B 核心基础库（换脸 `DF/FS` 被盗脸受害者为 `B`，表情重演 `F2F/NT` 受害者为 `A`）；实验 6 同时拿 `test` 40 真片检验 Branch A 在压缩真片上的误报控制 |
| **FF++ 局部像素混剪集**<br>(5 帧余弦过渡真-假-真 `.mp4`：`val 65`、`test 115` + `Case 2`) | **`val 65段`: 仅验证区间阈值（未训网络）**<br>**`test 115段`: 纯测试** | **主场测组件 B3 (`TrackTempoNet`) + 组件 B4 (`Stage 4` 区间解码)**；*实验 6 将 `test 115段` 过全级联线（先 A 后 B）* | ① 测 `[t_start, t_end]` 秒级时间定位（实验 2）；② 实验 6 实测单用 Branch A 在 `5% FPR` 下对这 115 段混剪**漏检 `65.2%`**，流转至 Branch B 后被 `96.5%~97.4%` 兜底抓获，**证明必须级联 Branch B** |
| **FF++ FaceShifter (`c23`)**<br>(`test` 切分 `140` 对真假视频) | **纯盲测（0 帧参与训练/校准）** | **主场测组件 B2 (`GenD-CLIP`) + 组件 B3 (`TrackTempoNet`)** *(实验 6 抽 `40` 段入级联面板)* | 检验系统对**训练期从未见过的高保真抗遮挡换脸新算法**的零样本泛化能力（实验 1 / 4 / 5 / 6） |
| **Google DFD**<br>(28 名演员严格按人切分：`14 / 4 / 10`) | **`01..14`: 仅训组件 B3 身份融合（不训 B2，仅作早停监控）**<br>**`15..18`: 校准 $	au_{	ext{id}}$**<br>**`19..28`: 纯盲测** | **组件 B3 (`TrackTempoNet` 身份头)、组件 B4 (`Stage 4`)**；**盲测 `Test-10` (`866` 对) 测 B2+B3** | 训练并检验“同一演员跨不同拍摄场景”的参考照定向维权四象限准确率（实验 1 & 实验 3） |
| **Celeb-DF-v2**<br>(官方 `518` 测试集 + `966` 跨访谈配对) | **纯盲测（全库 0 帧参与训练/校准）** | **组件 B2 (`GenD-CLIP`) + 组件 B3 (`TrackTempoNet`) + Tab 2 (`1:N` 溯源)** | 最高难度**完全跨库零样本检验**：考核真实网络明星访谈跨光照/妆造条件下的泛化率与维权准确度（实验 1 / 3 / 5） |

---

## 三、核心实验设计与关键结论（按“汇报主线”与“辅助佐证”分层）

> 全部定量表格（含 1000× Bootstrap 95% CI）详见 **[outputs/RESULTS.md](outputs/RESULTS.md)**，对应命令与核查指引详见 **[docs/EXPERIMENT_AUDIT_GUIDE.md](docs/EXPERIMENT_AUDIT_GUIDE.md)**。

### 3.1 主线核心实验（建议课堂 PPT 重点呈现，串起完整论证）
1. **实验 6 · 双分支级联互补性同源实证（对应 [`fig6`](outputs/figures/fig6_exp6_cascade_complementarity.png)，`eval/run_exp6_cascade.py`）**
   - **验证逻辑**：将 Branch A（`DefakerOne2`）与 Branch B（`FaceGuard` 端侧 `B/16` / 云端 `L/14`）放在同一组 **315 段原生 `.mp4` 混合威胁面板**（40 真 + 40 全生成 `FilmBench` + 120 整段换脸 + 115 局部混剪）上，统一控制 **`5%` 真片误报率**对决。
   - **关键结论**：单用 Branch A 对 115 段局部混剪召回仅 **`34.78%`**（`F1 = 76.61%`），单用 Branch B 对全生成戏剧召回仅 **`32.50% / 22.50%`**；**双分支级联（`DefakerOne2 + Cloud L/14`）闭合双向盲区，综合异常 F1 冲至 `95.70%`、统一风险 AUROC 达 `96.92%`**。
2. **实验 1 主结果 · 单帧主干零样本跨库泛化（对应 [`fig1`](outputs/figures/fig1_exp1_cross_dataset_ablation.png)，`eval/run_exp1_report.py`）**
   - **验证逻辑**：对比课程基准 `Baseline 0 (EfficientNet-B4)` 与仅在 `FF++ train` 微调 `LayerNorm` 的 `GenD-CLIP`（端侧 `B/16` / 云端 `L/14`）在完全未见过的库上的视频级 AUROC。
   - **关键结论**：`GenD-CLIP L/14` 仅微调 **`0.0355%`** 参数（`454 KB`），零样本 `Celeb-DF-v2 (518)` AUROC 从 `B4` 的 `81.62%` 跃升至 **`94.89%`**，`DFD Test-10` 达 **`96.45%`**，未见高保真 `FaceShifter` 从 `63.76%` 跃升至 **`86.24%`**。
3. **实验 2 主结果 · 时序局部定位、抗频闪与路人抑制（对应 [`fig2`](outputs/figures/fig2_exp2_temporal_localization.png)，`eval/run_exp2_temporal.py`）**
   - **验证逻辑**：在 115 段局部像素混剪与多人背景测试集上，评估正式时序模型 `TrackTempoNet-BiGRU` 相对于单帧无平滑基线的定位精度、真片频闪（`Flips/min`）与背景路人误报（`BG-FPR`）。
   - **关键结论**：端侧 `BiGRU (B/16)` 将真片频闪从 `40.44 Flips/min` 压降至 **`1.48`**（降幅 `96.3%`），路人误报 `BG-FPR` 从 `13.62%` 降至 **`5.91%`**，`AP@tIoU=0.75 = 60.88%`；云端 **`TrackTempoNet-L/14`** 进一步将 **`AP@0.50` 推高至 `79.02%`、`AP@0.75` 至 `73.33%`、路人误报压低至 `0.79%`**。
4. **实验 3 · 特定人物定向肖像维权四象限评估（对应 [`fig3`](outputs/figures/fig3_exp3_quadrant_confusion_roc.png)，`eval/run_exp3_quadrant.py`）**
   - **验证逻辑**：在跨场景 `DFD Test-10 (866 对)` 与跨访谈 `Celeb-DF-v2 (966 对)` 上，评测“参考照真伪 + 目标身份四象限判定（本人真/本人假/非本人真/非本人假）”。
   - **关键结论**：相比传统“先认脸再判假”硬规则（`49.97% / 45.86%`），`TrackTempoNet` 将四象限 `Macro-F1` 分别提升至 **`80.86%`（`DFD`）与 `80.32%`（`Celeb-DF-v2`，`TPR@5%FPR = 90.00%`）**；且因训练时使用了 `50%` 参考照随机丢弃，无参考照通用模式下 AUROC 仍高达 `97.87% / 95.80%`。

### 3.2 辅助消融、边界分析与端侧部署验证（汇报可一笔带过或作答辩备查）
- **内部架构消融（权重已归档至 [`models/ablations/`](models/ablations/)）**：证明为什么最终选 `GenD-CLIP + 对称退化`（实验 1 中 `Linear Probe / LoRA / 无对称增强` 跨库掉点显著）以及为什么选 `BiGRU + 6D 画质门控 + 帧间差分`（实验 2 中 `1D-TCN` / `Transformer` 频闪更高，去掉 `q_t` 或差分后 `AP@0.75` 从 `60.88%` 掉至 `~55.7%`）。
- **实验 4 & 5 · 概率校准低清拒判与高难样本边界（[`fig4`](outputs/figures/fig4_exp4_calibration_risk_robustness.png), [`fig5`](outputs/figures/fig5_exp5_error_analysis.png)）**：同域多人低清场景下，`<48px` + 画质门控 $g_t$ 拒判将选择性错误率从 `10.70%` 压至 **`8.19%`**；高清大脸未见 `FaceShifter` 通过升级 `Cloud L/14` 将视频误判率从 `57.86%` 降至 **`36.43%`**、`NeuralTextures` 降至 **`10.00%`**。
- **实验 7 · 端侧 ONNX INT8 动态量化与剪枝帕累托前沿（[`fig7`](outputs/figures/fig7_efficiency_pareto.png)）**：`GenD-CLIP B/16` 动态 INT8 量化将体积从 `327.53 MB` 压缩至 **`84.70 MB` (`3.87×`)**，普通 CPU 单帧推理提速至 **`195.30 ms` (`1.57×`)**，视频级 AUROC 保持 **`100.00%`**（帧级 `ΔAUROC = -0.64%`）；`BiGRU` 剪枝可进一步压至 `303.7 KB / 33.8 ms`。

---

## 四、快速上手与实验图表索引

### 1. 启动三 Tab 统一交互工作台 / 运行测试
```bash
# 启动三 Tab Gradio 工作台（Tab 1 定向维权 · Tab 2 1:N 溯源 · Tab 3 双分支级联筛查）
python -m app.workbench

# 运行核心单元测试与 V2 级联/量化/剪枝测试
python -m pytest tests/test_phase1_foundation.py tests/test_v2_cascade_and_efficiency.py --basetemp=D:/dl_track_cache/pytest_tmp -v
```

### 2. 实验总报告与高清科研图表（制作汇报材料首选）
- **[outputs/RESULTS.md](outputs/RESULTS.md)**：实验 1～7 完整定量指标汇总表；
- **[outputs/figures/](outputs/figures/)**：`fig1`～`fig7` 共 7 张 300-DPI 科研图表（`.png` 与矢量 `.pdf` 双格式）；
- **[docs/EXPERIMENT_AUDIT_GUIDE.md](docs/EXPERIMENT_AUDIT_GUIDE.md)**：各实验复现命令、参数设定与核查索引；
- **[models/README.md](models/README.md)**：正式主力模型 vs `ablations/` 归档权重清单。

---

## 五、仓库目录总览

| 目录 | 内容说明 |
| :--- | :--- |
| [src/](src/) | 统一引擎核心（`src/cascade/` 双分支级联路由与批筛流水线、`src/perception/`、`src/models/`、`src/calibration/`） |
| [train/](train/) | Colab GPU 静态主干训练、V2 云端升级 (`cloud_v2_upgrade.py`) 及 `TrackTempoNet` 训练 (`train_track_tempo.py`) |
| [eval/](eval/) | Stage 4 校准、实验 1～7 评测与 300-DPI 图表生成、[generate_results_md.py](eval/generate_results_md.py) |
| [app/](app/) | 三 Tab Gradio 交互工作台 ([app/workbench.py](app/workbench.py)) |
| [tests/](tests/) | Phase 1 基础单测、Phase 4 端到端回归测试与 V2 级联/量化/剪枝测试 ([test_v2_cascade_and_efficiency.py](tests/test_v2_cascade_and_efficiency.py)) |
| [models/](models/) | **仅存放最终选定的正式主力模型**（`gend_clip/`、`track_tempo/`、`calibration/`、`yunet/`）；消融与剪枝对照权重已单独归档至 [models/ablations/](models/ablations/) |
| [outputs/](outputs/) | 实验 1～7 定量 JSON、[RESULTS.md](outputs/RESULTS.md)、`figures/fig1..fig7` 300-DPI 图表及 Baseline 0 产物 |
| [docs/](docs/) | [老师要求.md](docs/老师要求.md)、[EXPERIMENT_AUDIT_GUIDE.md](docs/EXPERIMENT_AUDIT_GUIDE.md)、[OVERNIGHT_PROGRESS.md](docs/OVERNIGHT_PROGRESS.md)、[V2_UPGRADE_PROGRESS.md](docs/V2_UPGRADE_PROGRESS.md) |
| [scripts/](scripts/) | Baseline 0 原始脚本（原样保留）+ `colab_cli.sh` |
