# RoyaleMind M6 推理基线与验收交接

2026-12-18 · 本机 RTX 4090 Laptop · 源码 `0995e14` · Baseline

**FP32 检测器返回 CPU 框的典型耗时为 YOLO11s 9.73 ms、YOLO26s 10.34 ms。** 两者前向 P50 相差 0.67 ms，五轮的尾部延迟波动远大于此差距。后续比较 TensorRT FP16 时应同机、同图、同负载重跑 FP32。实机保持 M5.3，暂不据此选型或切换。

## 测量结果

每轮 200 帧，每模型五轮。在单个持续运行的进程中预热后测量，每帧计一次，按轮用 NumPy 线性插值取 P50 和 P95，再分别报告五轮的中位数及最小至最大值。单位为毫秒，每格括号内为轮间范围。五轮重复使用同一组图片。

| 模型 | 前向 P50 | 前向 P95 | 检测器 P50 | 检测器 P95 |
|---|---:|---:|---:|---:|
| YOLO11s | 7.17（6.74–7.31） | 11.26（8.36–15.78） | 9.73（9.32–10.28） | 14.87（11.07–20.26） |
| YOLO26s | 7.84（7.70–8.46） | 11.58（9.43–18.70） | 10.34（10.20–11.56） | 14.48（11.92–23.73） |

| 轮次 | 11s 前向 P50 / P95 | 26s 前向 P50 / P95 | 11s 检测器 P50 / P95 | 26s 检测器 P50 / P95 |
|---|---:|---:|---:|---:|
| 1 | 7.31 / 15.78 | 8.46 / 18.70 | 10.28 / 20.26 | 11.56 / 23.73 |
| 2 | 6.74 / 8.36 | 7.74 / 13.97 | 9.32 / 11.07 | 10.51 / 17.53 |
| 3 | 7.30 / 11.26 | 7.70 / 11.46 | 10.08 / 15.00 | 10.33 / 14.48 |
| 4 | 6.97 / 8.63 | 7.84 / 9.43 | 9.33 / 11.14 | 10.20 / 11.92 |
| 5 | 7.17 / 11.59 | 8.05 / 11.58 | 9.73 / 14.87 | 10.34 / 14.15 |

- **前向**沿用 `m6_train.predict` 的 Ultralytics `result.speed["inference"]`，方便核对旧报告。**检测器**用 `perf_counter_ns` 计时，在 CUDA 同步后从内存中的裁剪图开始，含预处理、推理、后处理和框转 CPU 列表，结束前再次同步。排除磁盘读取、坐标取整、RGB 读数、单位匹配、采集和策略。不能从此表推算实机动作延迟。
- 环境为 Windows 11 Pro 10.0.26200、i9-13980HX、约 64 GiB RAM、RTX 4090 Laptop 16376 MiB、驱动 581.57。独立环境用 Python 3.11.16、Torch 2.11.0+cu128、torchvision 0.26.0+cu128、Ultralytics 8.4.160、OpenCV 5.1.0.95、NumPy 2.4.6。
- 按固定顺序预载 8 局各 25 张原图，每局含 15 张分散帧及 10 张连续密集帧。720 × 1280 的 BGR 图取行 `[64:1024]`，方形补边至 960，`rect=False`、`device=0`、batch 1、`half=False`、输出阈值 0.10。两模型各用前 20 帧预热，奇数轮先跑 11s，偶数轮先跑 26s。
- 测量进程在本地时间 21:58:56 至 21:59:38 运行。已将测速窗口通知主会话。启动前 GPU 利用率快照为 29%，尾段一次为 69%、59°C、1845 MHz。连续采样文件未写入有效数据，无法证明全程空闲或恒频。笔记本动态功耗、后台负载、进程调度和同步均可能影响尾延迟。第一轮两模型的 P95 均最高，全部保留。README 历史前向 P50 / P95 分别为 21.08 / 23.29 和 43.52 / 49.05 ms，当时另有显卡负载。此次仍是 PyTorch，差异不能算作 TensorRT 收益。

## 准确性复核

依据 README 第 8 节、ARCHITECTURE 的 M6 离线试验及本机历史评分复核。200 张原图逐一与事件 SHA-256 相符，两个 `best.pt` 与 ARCHITECTURE 校验表相符。重算 M5.3 的 `diag.jsonl` 与历史文件逐字节相同。两模型每轮 200 帧的预测列表（含框、类别及置信度）均与各自历史输出一致。十份评分去除名称及耗时后也相同。工作树补齐历史图片后，`royale312` 下 `python -m pytest -q` 通过 150 项，无跳过。

| 方法 | 定位 | 可读且阵营一致 | 匹配后命中 / 411 | 敌方命中 / 130 | 血量 MAE（百分点，样本数） |
|---|---:|---:|---:|---:|---:|
| M5.3 单帧 | 331 | 328 | 289（70.3%） | 104 | 5.04（289） |
| YOLO11s | 380 | 366 | 337（82.0%） | 111 | 4.20（336） |
| YOLO26s | 392 | 379 | 342（83.2%） | 113 | 4.29（341） |

评分固定置信度 ≥0.25，原图中心横向容差 12 像素、纵向 6 像素，一对一匹配。M5.3 定位即约束阵营，模型在读数时才约束。沿用相同历史单位列表，不计缓存。YOLO26s 从 379 条可读候选降到 342 条命中，需追查其中 37 条。**此表仅检验血条位置与阵营，缺少完整兵种身份真值。** 其中 8 帧与更早的标注重叠，全部 200 帧仅供开发诊断。

## 复现方法

在本工作树的 `github\RoyaleMind` Git 根目录运行。历史数据和权重未入 Git，本工作树已准备所需文件。若新建工作树，从本机原仓库按相对路径复制 `runs/m6` 下的 `sample.jsonl`、`blind0/labels.jsonl` 和 `blind1/labels.jsonl`、两份 `runs/m6/models/pilot_<模型>/weights/best.pt`，以及清单各局的 `runs/<game>/events.jsonl` 和清单所列 `native/<六位帧号>.png`。不要在原仓库重建或覆盖历史结果。

```powershell
$base = 'D:/ruanjian/miniconda3/envs/royale312/python.exe'
$vision = 'D:/ruanjian/venvs/royale-vision/Scripts/python.exe'
$tag = 'fp32_' + (Get-Date -Format yyyyMMdd_HHmmss)
# 仅当工作树没有开发诊断文件时重建
if (!(Test-Path runs/m6/diag.jsonl)) {
    & $base -m royale.m6_eval
    if ($LASTEXITCODE) { throw 'diagnostics failed' }
}
& $vision -m royale.m6_bench $tag --repeats 5
if ($LASTEXITCODE) { throw 'benchmark failed' }
& $base -c "from royale.m6_compare import compare; import sys; [compare(f'bench/{sys.argv[1]}/{m}_{i}') for m in ('yolo11s','yolo26s') for i in range(1,6)]" $tag
if ($LASTEXITCODE) { throw 'scoring failed' }
Get-Content "runs/m6/bench/$tag/summary.jsonl"
```

每次用新标签。原始结果在本工作树 `runs/m6/bench/fp32_1218/`，含每轮预测、评分及 `summary.jsonl`，其中 `inference` 与 `wall_ms` 数组均按 P50、P95 排列。清单 SHA-256 为 `6d11298bfe7805519c141e36a1339ee247c0cca4e768ec189be0d53436d81bd0`，重建诊断 SHA-256 为 `5b5328a3ed26f670a467893305ade8d52fde3c8364c903de447d92909903d9e3`。

## 后续验收边界与分工

- 主会话独占 MuMu Android 12 的 Null's Royale 新局采集和独立目视标注，交接目录为 `C:\Users\xiaoming\Desktop\github\RoyaleMind\runs\m6\fresh_1218`。预期提供 `sample.jsonl`、`labels.jsonl`，兵种归属另记。本次测速没有读取新局。工作流在独立工作树实现 TensorRT、归属改进、双模型影子评估及验收代码和文档，原仓库的 runs、vendor 只读。不要并发操作 MuMu。
- Kettu《RoyaleMind M6｜视觉训练与验收计划》提出新局至少 200 帧，争取覆盖三套卡组及至少 200 条可见核心单位血条。按整局隔离并留出未调参的新局。打开保留集前冻结候选、阈值及验收口径。建议目标为可见核心主血条正确归属且读出 ≥95%，直接读数归属正确率 ≥99%，可判定且匹配的血量 MAE ≤5 个百分点。另报误报、缓存、受击误差和轨迹换号，普通蝙蝠及骷髅评数量、阵营、位置和存活。按局列分母和不确定性。
- 计划初拟采集到 GameState、采集到动作均报 P50 / P95，端到端 P95 较同条件 M5.3 增幅 ≤10%，无新增超时。未指定前向加速倍数。应配对测 FP32 与 FP16，检查框、分类、读数、归属变化及回退路径。以上端到端指标和归属指标本轮未验证。
- General 与 Active IL 以同一采集 PTS 和出牌确认历史分别无点击回放，比较输入、动作和部署回执。保留原版回退，不改两套 FirstLight 权重、决策或自主等待。独立复查和新局验收通过后才可切换实机视觉，之后再开展兵种检测训练。
