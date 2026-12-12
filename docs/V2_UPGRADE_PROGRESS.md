# FaceGuard V2 双分支级联升级、高精/轻量化实验与答辩交付进度账本 (V2 Upgrade Progress Log)

> 启动时间：2026-12-12 17:32 (UTC+8)
> 完成核销时间：2026-12-12 21:20 (UTC+8)
> 主机：`eve` (Windows 11 CPU-only, 磁盘隔离：大缓存/量化权重/新特征全部落盘 `D:\dl_track_cache\`，零写入 OneDrive 暂存或 `C:` 盘)
> 核心目标：深度合并 `FaceGuard`（实拍局部换脸鉴伪与时段定位）与组员姜承昊 `ai-video-detection-lab`（`DefakerOne2` 全生成 AIGC 视频路由），完成实验 6 级联互补性实证、`TrackTempoNet-L/14` 云端高精升级、实验 7 INT8 量化与剪枝帕累托前沿、3 项历史统计细节修复、代码重构及 Google Research 风格双格式课堂答辩 PPT + 逐页讲稿交付。

---

## 一、四阶段总览 Checklist

- [x] **Phase A.1–A.3（双分支级联系统合并与三 Tab 工作台）**：归档架构图至 `docs/assets/system_architecture_target.jpg`（`.gitignore` 已隔离）、新增 `src/cascade/`（`aigc_router.py` + `unified_pipeline.py`）、升级 `app/workbench.py` 三 Tab 级联筛查工作台（兼容原有 4 案例 `<0.5s` 瞬时加载 + 6 组双分支咬合演示）
- [x] **Phase A.4 & B.1（Colab GPU 实验 6 级联互补性 + Cloud `TrackTempoNet-L/14`）**：在单台 Colab `L4` GPU（`faceguard_v2`）上连续完成 `DefakerOne2 preview (Qwen3.5-2B)` 319 段原生 `.mp4` 整帧推理 + 全量 `9,355` 段 `GenD-CLIP ViT-L/14` (`z_dim=1024`) 轨迹抽取 + `TrackTempoNet-L/14` 12 轮训练、Stage 4 校准及 1000× Bootstrap 全基准评测，回传 `models/track_tempo/track_tempo_l14_bigru.pt` (`0.95 MB`) 与 `models/calibration/calibration_params_l14.json`
- [x] **Phase B.2–B.4（端侧 INT8 量化/剪枝、3 项统计细节修复与代码重构）**：完成 `gend_vit_b16_int8.onnx` 动态 INT8 量化（`327.53 MB → 84.70 MB, 3.87×`）与 `BiGRU` 4 档剪枝消融（`h=64 / 50% L1 / h=32 / h=16`）；完成实验 2 独立 5% FPR 校准、实验 3 `np.interp` 上包络 ROC 插值与 `tau_id` 扫描、实验 4 双场景拆分 Risk-Coverage 及公共工具重构
- [x] **Phase C（Google Research 风格课堂答辩 PPT 双格式 + 14 页逐页视觉质检 + 讲稿）**：基于最新落盘的 7 组实验与 `Cloud L/14` JSON 渲染终版 `faceguard_defense.pdf`（`pypdf` 校验仅内嵌 `/STZhongsong`、`/FangSong`、`/TimesNewRomanPSMT` 三字体，零假粗体）、可编辑 `FaceGuard_深度学习大作业汇报.pptx` 与 `speaking_script.md`，并逐页 `read_file` 质检 `slide-01..14.png` 至零重叠、零截断
- [x] **Phase D（收尾核销与交付同步）**：Colab `Active assignments: 0` & `Usage rate: 0.00/hr` 终审核验（余额 `2458.03 CU`）、全量 `pytest` 24/24 PASSED、`.gitignore` 隐私与体积审计、`git push origin main`、打包校验 `D:\dl_track_cache\handoff\03_FaceGuard_Final_Slides_and_Script.zip` (`13.15 MB`)

---

## 二、Colab 算力会话起止账单 (`yu.pan.3208@gmail.com`)

| 会话名 | GPU 规格 | 启动时间 (UTC+8) | 结束时间 (UTC+8) | 起始余额 (CU) | 结束余额 (CU) | 消耗 (CU) | 状态核验 |
| --- | --- | --- | --- | ---: | ---: | ---: | --- |
| `faceguard_v2` (首轮 OAuth 探针) | `L4` (A100 503 自动回退) | 17:45 | 17:48 | 2465.96 | 2465.96 | 0.00 | `trap` 正常释放 (`0` active) |
| `faceguard_v2` (分片上传与依赖校验) | `L4` | 18:01 | 18:49 | 2465.96 | 2464.57 | 1.39 | `trap` 正常释放 (`0` active) |
| `faceguard_v2` (正式全链路：Exp 6 `319` `.mp4` + `L/14` `9,355` 轨迹抽取/训练/评测) | `L4` | 18:51 | 21:20 | 2464.57 | **2458.03** | **6.54** | `trap` 正常释放 (**`Active assignments: 0`, `Usage rate: 0.00/hr`**) |
| **合计消耗** | — | — | — | **2465.96** | **2458.03** | **7.93 CU** | 零残留、零超支 |

---

## 三、阶段执行日志与关键指标提升明细

### 1. Phase A 双分支级联融合与实验 6 真实 GPU 互补性实证
- **系统融合**：实现 `src/cascade/aigc_router.py`（`DefakerOne2 preview · Qwen3.5-2B`，`2 FPS` 均匀抽样 + `8s/2s` 滑窗评分 + 无 GPU 缓存/优雅回退模式）与 `src/cascade/unified_pipeline.py`，将 `app/workbench.py` 升级为三 Tab 交互工作台。
- **实验 6 同源 315+4 段完整 `.mp4` 推理发现**：
  - `DefakerOne2`（原始 `0.50`）在现代高清基准（`GenBuster` `100%`、`FilmBench 40` 滑窗复检 `92.5%` / `expanded300` `97.0%`、黄仁勋实拍 `0.0110`）表现极强，但在 `FF++ c23` 重压缩实拍说话人视频上存在 `30.0%` 压缩伪影误报；
  - 在与 `FaceGuard` 同等的 **5% 真实视频误报工作点**（`τ_A = 0.9960`）下，单用 `DefakerOne2` 在 `115` 段实拍局部混剪视频上整片召回骤降至 **`34.8%`**（且无时段定位与背景路人隔离），而单用 `FaceGuard` 在无五官拼接缝的 `FilmBench 40` 全生成短剧上召回仅 **`32.5%`**；双分支校准级联完美闭合双向盲区。

### 2. Phase B.1 云端高精档 `TrackTempoNet-L/14` 全链路跃升
- 基于 `GenD-CLIP ViT-L/14 (+Sym-Deg)` 抽取全量 `9,355` 段 `z_dim=1024` 轨迹特征并训练 `TrackTempoNet-L/14`（最优 Epoch 6，验证帧 F1 `0.8150 → 0.8800`，Stage 4 校准 $T_{\text{fake}}=2.2636, \tau_{5\%}=0.6828$）：
  - **实验 2 时序定位**：`AP@tIoU=0.75` 从端侧 `B/16` 的 `60.88%` 大幅提升至 **`73.33%`**（`+12.45%`），`AP@0.50` 从 `67.56%` 提升至 **`79.02%`**，帧 F1 从 `80.00%` 提升至 **`85.25%`**，多人背景路人误报 `BG-FPR` 从 `5.91%` 压降至 **`0.79%`**！
  - **实验 3 四象限肖像维权**：`DFD Test-10` 四象限 Macro-F1 从 `75.04%` 提升至 **`80.86%`**（通用模式 AUROC `97.87%`）；`Celeb-DF-v2` 跨访谈 Macro-F1 从 `77.44%` 提升至 **`80.32%`**（`TPR@5%FPR = 90.00%`，通用模式 AUROC `95.80%`）。
  - **实验 5 未见高保真算法攻克**：未见 `FaceShifter` 端到端误判率从 `Edge B/16` 的 `57.86%`（漏检 `80/140`）骤降至 **`36.43%`**（漏检降至 `50/140`，轨迹 AUROC `84.83%`）；`NeuralTextures` 微弱唇动误判率从 `21.43%` 减半至 **`10.00%`**；`Celeb-DF-v2` 轨迹 AUROC 达 **`95.25%`**！

### 3. Phase B.2 端侧 ONNX INT8 动态量化与时序剪枝帕累托（实验 7）
- **静态主干动态 INT8 量化**（`D:\dl_track_cache\weights\gend_vit_b16_int8.onnx`）：体积从 `327.53 MB` 压缩至 **`84.70 MB` (`3.87×`)**，`eve` CPU 单帧推理从 PyTorch `306.48 ms` / ONNX FP32 `226.34 ms` 提速至 **`195.30 ms` (`1.57×`)**，批处理吞吐 `6.07 FPS`，帧级 AUROC `99.02% → 98.37%`（`ΔAUROC = -0.64%`），视频级 AUROC 保持 **`100.00%`**。
- **时序网络结构化/非结构化剪枝**：`h=64 + 50% L1` 非零权重减半至 `114,082`（`492.5 KB`, `AP@0.75 = 63.48%`, `Celeb-DF Macro-F1 = 79.64%`）；结构化中剪枝 `h=32` 参数降至 `74,470`（`303.7 KB`, `AP@0.75 = 60.57%`）；极限轻量化 `h=16` 参数仅 `25,574`（`112.7 KB`）。

### 4. Phase B.3 三项历史统计瑕疵彻底修复
- **实验 2**：`BiGRU`、`1D-TCN`、`Transformer`、`w/o q_t`、`w/o diff` 各变体全部独立在验证集做 Temperature Scaling 与 `5% FPR` 标定，实现 100% 公平横向消融。
- **实验 3**：`compute_tpr_at_fpr` 引入 ROC 上包络 `np.interp` 线性插值，消除并列高分台阶跳跃导致的 Bootstrap CI 越界，并新增 `tau_id ∈ [0.25, 0.70]` 敏感性扫描。
- **实验 4**：将 Risk-Coverage 拆分为「① 同域+低清多脸（拒判后风险 `10.70% → 8.19%`）」与「② 高清未见 `FaceShifter`（升级 `Cloud L/14` 后同口径风险 `36.04% → 27.84%`，视频误判 `57.86% → 36.43%`）」同框对比。
