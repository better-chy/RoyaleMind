# M6 可选 TensorRT FP16 前向

2026-12-18 · Optimize · **仅供离线开发**。本机两轮对照中，YOLO11s 和 YOLO26s 的检测器 P50 分别降低约 58% 和 60%。独立复测、新局归属及完整链路验收仍待完成。实机保持 M5.3。

## 链路与回退

[FP32 基线](M6_BASELINE.md)的性能追踪显示，前向占检测器墙钟约 74%–76%。`m6_trt` 使用 Ultralytics 8.4.160 和 TensorRT 10 导出固定 batch 1、960 方形引擎，允许 FP16 和层融合。输入输出保留 FP32，沿用原补边、归一化、外部 NMS、CPU 框、取整和原图偏移。此版本用 `nms=None` 保留原始检测头，`False` 可能选择免 NMS 分支。两款实测均为 `end2end=False`，输入 1×3×960×960，输出 1×6×18900，类别依次为血条和徽标。

- 在视觉环境调用 `yolo, torch = royale.m6_train.setup()` 后，每个模型创建一个 `royale.m6_detector.Detector(name, yolo, torch, engines=目录)`，串行传入 720×1280 原始 BGR 图的 `image[64:1024]`。返回 `detections` 和 `speed`。常驻上下文及缓冲区由 Ultralytics 管理。两个模型都观察到 CUDA Graph 重放路径，Nsight Systems 的五帧抽查均有 `xmma_fprop_implicit_gemm_f16f16` 内核。部分运算仍用 FP32。
- 不传目录走原版。只加载可信的本机引擎。加载前核对权重与引擎 SHA-256、TensorRT 版本，首次返回前检查检测头、类别、形状、数据类型及导出参数。目录缺失、校验或执行失败时告警并停用该实例的引擎，以对应原权重重试当前帧。原版也失败则抛出异常。回退需重新加载模型，不能保证故障帧时延。测速强制 `strict=True`，TRT 失败时中止，避免混入 FP32。
- 使用独立 `royale-vision` 环境，新增 `tensorrt-cu12==10.13.3.9`（同版 bindings、libs）、`nvidia-cuda-runtime-cu12==12.8.90`、`onnx==1.19.1`。原 Torch、torchvision、Ultralytics 版本见基线。使用 ONNX opset 17，工作空间上限 2 GiB。引擎随 GPU 和软件环境变化，换机应重新构建。引擎及同名 JSON 一起保存于忽略目录 `runs/m6/engines/fp16_1218`。
- 实测 `royale312` 下 `python -m pytest -q` 通过 155 项。视觉环境 `pip check` 通过。两款模型各自模拟缺失目录，以及在成功推理后令 TensorRT 后端 forward 抛出异常。前者首帧、后者故障帧和下一帧均与历史 FP32 检测列表一致。未模拟 CUDA 设备丢失。

## 开发集短测

同一进程预载 8 局 200 帧，每个后端预热 20 帧。第一轮依次跑 11s 原版、11s TRT、26s 原版、26s TRT，第二轮反序。每个单元格为两轮各自 P50 / P95 的中位数，单位 ms。检测器从裁剪图到 CPU 列表，保留原 CUDA 同步边界，不含读盘、血量测量、归属、采集或策略。此次用于检查实现，仍需五轮配对复测。

| 模型 | 原版前向 | TRT 前向 | 原版检测器 | TRT 检测器 |
|---|---:|---:|---:|---:|
| 11s | 6.84 / 7.87 | 1.57 / 2.26 | 9.14 / 10.36 | 3.86 / 4.64 |
| 26s | 7.65 / 9.01 | 1.62 / 2.30 | 9.88 / 11.52 | 3.96 / 4.66 |

两轮 800 份原版输出均与历史一致，TRT 两轮逐帧一致。按原口径输出阈值 0.10、评分阈值 0.25、411 条血条、敌方 130 条。下表 MAE 为百分点，括号内为可评分样本数。

| 模型 | 定位 | 可读同阵营 | 匹配命中 / 输出 | 敌方命中 | 血量 MAE |
|---|---:|---:|---:|---:|---:|
| 11s 原版 | 380 | 366 | 337 / 339 | 111 | 4.20（336） |
| 11s TRT | 380 | 367 | 338 / 340 | 112 | 4.20（337） |
| 26s 原版 | 392 | 379 | 342 / 344 | 113 | 4.29（341） |
| 26s TRT | 392 | 379 | 342 / 344 | 113 | 4.30（341） |

逐帧按类用原中心容差一对一比较。0.10 下 11s 血条和徽标各少一框、各多一框，26s 血条少一框、多一框，徽标少三框。0.25 下仅 11s 在样本 130 多一个血条框，配对框的整数边界最大变化 1 像素。按历史单位索引复核，11s 在样本 92 新增一个敌方读数。两款各有 9 个既有读数改变，最大变动分别为 2.56、2.16 个百分点。开发集缺乏完整兵种归属真值，不能据此确认单位身份或选择上线模型。

## 复测

在 Git 根目录执行。若已有本机引擎则直接复用，否则给构建命令一个新目录。去掉 `--engines` 即原版双模型基准。短测原始记录在 `runs/m6/bench/optimize_1218`。

```powershell
$vision = 'D:/ruanjian/venvs/royale-vision/Scripts/python.exe'
$base = 'D:/ruanjian/miniconda3/envs/royale312/python.exe'
$engines = 'runs/m6/engines/fp16_1218'
if (!(Test-Path $engines)) {
    & $vision -m royale.m6_trt $engines
    if ($LASTEXITCODE) { throw 'engine build failed' }
}
$tag = 'paired_' + (Get-Date -Format yyyyMMdd_HHmmss)
& $vision -m royale.m6_bench $tag --engines $engines --repeats 5
if ($LASTEXITCODE) { throw 'benchmark failed' }
& $base -c "import sys; from royale.m6_compare import compare; [compare(f'bench/{sys.argv[1]}/{m}_{i}') for m in ('yolo11s','yolo11s_trt','yolo26s','yolo26s_trt') for i in range(1,6)]" $tag
if ($LASTEXITCODE) { throw 'scoring failed' }
Get-Content "runs/m6/bench/$tag/summary.jsonl"
```

## 未过项

本步未改归属规则。两款 TRT 从可读同阵营到匹配命中仍分别净少 29、37 条。主会话独立采集并盲标，工作树未读取新局。按整局隔离，在打开留出集前冻结候选、阈值和指标。主会话约定 `owner` 为当前帧原始事件中 `state.allies + state.enemies` 的零基索引，未确认置空，`name` 不明也置空。不能用这些标签构造预测。

后续需验证核心血条正确归属读出率、直接归属正确率、血量误差、缓存及跟踪。General 和 Active IL 无点击影子应复用相同采集 PTS 和确认历史，分别核查采集到状态和动作的时延、超时及部署回执。独立复查与验收通过前保持原版实机，不改两个 FirstLight 大脑及自主等待，不启动兵种检测训练。
