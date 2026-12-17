# RoyaleMind

> 面向安卓模拟器的 **皇室战争（Clash Royale）端到端 AI 实战与强化学习研究平台**  
> 支持 60 FPS 高速视觉采集、模型无关的通用战况感知底座（`GameState`）、可插拔多策略大脑（规则引擎 / KataCR / FirstLight_CR / 未来自训模型），以及全自动匹配 → 实时对战 → 结算复盘闭环。

---

## 1. 系统整体架构

整套工程拆分为 **抓屏器 → 视觉底座（眼睛） → 可插拔策略（大脑） → 动作执行与安全熔断（手） → 离线录像评测（黑匣子）** 五个解耦层，所有上游开源仓库均放在 `vendor/` 下只读引用、零侵入修改。

```mermaid
flowchart LR
    M["MuMu 安卓 12<br/>Null's Royale 16.635.1"] -->|"scrcpy v5.1 (60 FPS)"| S["抓屏与设备层<br/>scrcpy.py / device.py"]
    S -->|"720×1280 RGB"| E["M4/M4.5 通用视觉底座<br/>六塔血量 / 手牌与形态 / 小数圣水 /<br/>跨帧实体追踪 / 对手记牌算费"]
    E -->|"模型无关 GameState"| B["统一 Policy 策略接口<br/>① CRBAB 规则基线<br/>② KataCR (WSL2 JAX)<br/>③ FirstLight_CR (PyTorch)"]
    B -->|"选卡 + 落点"| H["主控与安全熔断<br/>runner.py / confirmation.py"]
    H -->|"ADB 点击"| M
    E -.-> R["录像归档与离线评测<br/>runs/ · vision_eval · m5_probe"]
```

---

## 2. 当前项目进度（M0 → M5）

| 里程碑 | 核心目标 | 关键成果与验收数据 | 状态 |
|---|---|---|---|
| **M0 环境与基建** | 运行环境、模型校验、网络直连 | MuMu 6.8.21 Android 12 (`127.0.0.1:16384`, 720×1280)；Null's Royale `16.635.1`；13 个 OpenVINO 模型与 ADB SHA-256 校验；Clash 进程直连降延迟 | ✅ 完成 |
| **M1 高帧采集与标定** | 60 FPS 抓屏与 MuMu 布局校准 | 实现 `scrcpy v5.1` 协议解析 + PyAV 解码（60 FPS）；完成 MuMu 全屏坐标与 16 级塔血标定 | ✅ 完成 |
| **M2 自动对局闭环** | 无人值守完整对局 + 安全熔断 | 自动匹配→出牌→结算退回大厅，内置切窗停止/过期帧跳过/超时熔断；CRBAB 规则基线连续 5 局零报错（111/112 确认，0 超时） | ✅ 完成 |
| **M3 首个神经网络接入** | 统一 `Policy` 接口 + KataCR 接入 | 搭建 WSL2 RTX 4090 GPU 持久化推理桥，接入 KataCR `StARformer_3L__step50`（稳态前向 p50 15.4 ms，+86 MiB VRAM）；定位并修复塔视觉中心坐标与 MuMu 预览框偏差 | ✅ 工程通过（旧权重冻结） |
| **M4 通用视觉底座** | 解决残血/开局误判，支持多卡组 | 国王塔残血命中从 `0/11 → 10/11`（`703/573/27` 9/9 命中）；开局动画防抖拦截误判；双证据出牌确认（空槽+扣费）；小数圣水误差从 `0.413 → 0.038` 费；支持 `--deck hog26 / logbait / giant` 与普通/觉醒/英雄形态解耦 | ✅ 正式签收 |
| **M4.5 追踪与超时增强** | 服务强决策模型的关键感知 | 点 Battle 匹配等待超时放宽至 30s（未知界面保持 15s）；新增 `OpponentTracker`（对手公开卡池/轮转/圣水估算）与跨帧 `entity_id` + RGB 血量比例估计 | ✅ 完成 |
| **M5 FirstLight_CR 接入** | 接入开源多卡组强模型并实机验证 | 接入 `FirstLight_CR`（`General` 与 `Active IL` 双权重，GPU 端到端 p95 12.8–16.3 ms，156 MiB VRAM，合法率 100%）；完成 5 段录像离线抗噪消融与首批实机直播验证 | 🚧 第一阶段完成（持续优化中） |

---

## 3. 四策略实机与离线对比实测

### 3.1 离线 5 段录像横向对比（2,114 个共同决策点）

| 指标 | CRBAB（规则） | KataCR（JAX） | FirstLight `General` | FirstLight `Active IL` |
|---|---:|---:|---:|---:|
| 等待率 | 92.34% | 27.29% | 91.30% | 93.00% |
| 综合合法率（圣水+落点） | 100% | 70.85% | **100%** | **100%** |
| 端到端推理 P50 / P95 | 0.31 / 0.84 ms | 19.36 / 21.33 ms | **11.51 / 16.26 ms** | **10.89 / 12.83 ms** |
| 运行异常率 | 0% | 0% | 0% | 0% |

### 3.2 近期实机表现速览（M4 视觉底座 + 2.6 速猪）

- **`CRBAB` 规则基线**：实机 3:1 速推三冠（49.4 秒，8/8 出牌全确认）；M4 回归局 27/27 出牌全确认，读屏 p50 31 ms。
- **`KataCR`（换上 M4 新眼睛后）**：面对 16/17 级满级对手缠斗 166.5 秒并首次拆掉满级公主塔（1:3 负，8 张卡全部用齐，29/30 确认）。
- **`FirstLight Active IL`（实机首秀）**：面对满级 16 级对手硬守满常规 3 分钟拖进加时赛（207.8 秒，0:1 惜败，33/33 出牌全确认，含 4 次加农炮与 7 次火枪防守拉扯）。
- **`FirstLight General`（实机首秀）**：在默认 `argmax` 解码 + 当前单位血量覆盖率仅 41.3% 条件下极度保守，后半局卡手四张高费牌满 10 费等待被 0:3 推平（12/12 确认）——直接印证了离线配对扰动消融结果（**移除单位血量会导致 `General` 活跃决策变化 79.8%**）。

### 3.3 测试门禁现状

- 本地单元测试：**112 passed**（`pytest -q`）
- 上游 CRBAB 回归测试：**196 passed**（`check_upstream.py`）
- 模型与环境健康检查：`python -m royale doctor` & `pip check` 全部通过

---

## 4. 目录结构说明

```text
RoyaleMind/
├── ARCHITECTURE.md          # 详细工程架构与各阶段完整验收账本
├── README.md                # 项目总览与进度文档（本文件）
├── clients.toml             # 模拟器配置与多卡组预设（hog26 / logbait / giant）
├── constraints.txt          # Python 依赖版本约束
├── engine.lock              # 固定上游 CRBAB commit 锁文件
├── fetch_assets.py          # 下载并 SHA-256 校验 OpenVINO 模型与 scrcpy
├── check_upstream.py        # 校验上游测试套完整通过
├── royale/                  # 核心源码（按 抓屏 / 视觉 / 策略 / 主控 / 评测 分层）
│   ├── scrcpy.py            # scrcpy v5.1 H.264 实时流解析与 PyAV 解码
│   ├── device.py            # 设备封装与 ADB/scrcpy 统一接口
│   ├── layout.py            # MuMu 全屏布局标定与像素↔地格双向映射
│   ├── state_adapter.py     # 六塔多证据血量滤波与读屏适配
│   ├── vision.py            # 统一 GameState、手牌防抖与形态、小数圣水估计
│   ├── bars.py              # 塔血条与兵种血条定位/比例提取
│   ├── tracking.py          # 跨帧单位 entity_id 追踪与 OpponentTracker
│   ├── lobby.py             # 大厅/结算界面辅助校验
│   ├── policies.py          # 统一 Policy 协议、合法性校验与 Session 生命周期
│   ├── worker.py            # 独立子进程 JSONL 推理桥公共基类
│   ├── kata_adapter.py      # KataCR 特征转换与策略适配
│   ├── kata_worker.py       # WSL2 JAX/Flax 持久化 GPU 推理进程
│   ├── firstlight_adapter.py# FirstLight_CR ObservationV1 适配与 4 Hz 时钟对齐
│   ├── firstlight_worker.py # FirstLight PyTorch 持久化 GPU 推理进程
│   ├── confirmation.py      # 多证据出牌确认状态机（空槽 + 实际扣费 + 预览补牌）
│   ├── runner.py            # 自动匹配→打牌→结算主控循环与熔断保护
│   ├── shadow.py            # 只读影子策略旁观记录器
│   ├── recorder.py          # 帧/原图/事件黑匣子录制
│   ├── evaluation.py        # 离线回放与事件恢复工具
│   ├── vision_eval.py       # M4 视觉底座独立离线评测工具
│   ├── ablation.py          # 单变量消融实验脚本
│   ├── m5_probe.py          # M5 四策略横向对比与 Sim-to-Real 扰动探针
│   └── __main__.py          # CLI 入口（doctor / probe / capture / run / replay / evaluate）
├── tests/                   # 112 个本地单元测试
├── vendor/                  # (git ignored) 外部只读上游依赖：crbab / katacr / firstlight / scrcpy
└── runs/                    # (git ignored) 实机录像与离线评测产出
```

---

## 5. 快速使用指南

> 详细环境复现命令见 [`ARCHITECTURE.md`](ARCHITECTURE.md)。本地默认使用 `royale312`（Python 3.12）+ MuMu Android 12 (`127.0.0.1:16384`)。

```powershell
# 1. 环境与模型完整性体检
python -m royale doctor
python -m pytest -q

# 2. 用 CRBAB 规则基线自动打 1 局
python -m royale run --policy crbab --deck hog26 --serial 127.0.0.1:16384 --max-games 1 --keep-native

# 3. 用 KataCR 神经网络（WSL2 RTX 4090）自动打 1 局
python -m royale run --policy katacr --deck hog26 --serial 127.0.0.1:16384 --max-games 1 --keep-native

# 4. 用 FirstLight_CR 多卡组神经网络（Active IL / General）自动打 1 局
python -m royale run --policy firstlight --firstlight-variant active_il --allow-experimental --deck hog26 --serial 127.0.0.1:16384 --max-games 1 --keep-native

# 5. 只读影子模式（CRBAB 主控打牌 + FirstLight 旁观对比记录）
python -m royale run --policy crbab --shadow-policy firstlight --firstlight-variant active_il --serial 127.0.0.1:16384 --max-games 1 --keep-native
```

---

## 6. 下一步规划（Roadmap）

1. **M5 第二阶段 · 突破 Sim-to-Real 视觉瓶颈（方向四 + 方向一协同）**
   - 将场上单位血量覆盖率从 **41.3%** 大幅拉高（优化血条检测与单位关联）；
   - 补齐规则级近邻攻击目标估计与常见公开法术/投射物检测；
   - 排查 `FirstLight General` 满费等待问题并支持采样解码（`--sample`）对照，验证跨卡组（如巨人推进 `--deck giant`、经典飞桶 `--deck logbait`）实机表现。
2. **远期自训研究（可选，RTX A5000 24GB 工作站）**
   - 基于 `FirstLight_CR` 离线仿真器，尝试面向真机视觉缺口的 **加噪鲁棒蒸馏** 与 **自选卡组 PPO 专精微调**，实现“开源多卡组基准 + 自主专精模型”同台评测。
