# RoyaleMind

> 面向安卓模拟器的 **皇室战争（Clash Royale）端到端 AI 实战与强化学习研究平台**  
> 支持 60 FPS 高速视觉采集、模型无关的通用战况感知底座（`GameState`）、可插拔多策略大脑（规则引擎 / KataCR / FirstLight_CR / 未来自训模型），以及全自动匹配 → 实时对战 → 结算复盘闭环。

**2026-12-20 · [M6 独立验收未通过](docs/M6_ACCEPTANCE.md)，实机继续使用 M5.3。** 三套卡组共 216 帧、239 条核心血条。M6 多读对 17 条，仍有 3 次新增决策超限。三场实战由 M5.3 控制，2 胜 1 负。M6 尚未控制对战，胜率变化未知。

[实机使用](#quick-start) · [最新验收数据](docs/M6_ACCEPTANCE.md) · [技术架构](ARCHITECTURE.md) · [历史记录](docs/archive/m6/README.md)

---

## 1. 系统整体架构

整套工程拆分为 **抓屏器 → 视觉底座（眼睛） → 可插拔策略（大脑） → 动作执行与安全熔断（手） → 离线录像评测（黑匣子）** 五个解耦层，所有上游开源仓库均放在 `vendor/` 下只读引用、零侵入修改。

```mermaid
flowchart LR
    M["MuMu 安卓 12<br/>Null's Royale 16.635.1"] -->|"scrcpy v5.1 (60 FPS)"| S["抓屏与设备层<br/>scrcpy.py / device.py"]
    S -->|"720×1280 RGB"| E["M5.3 实机视觉<br/>六塔血量 / 手牌与形态 / 小数圣水 /<br/>实体追踪与血条 / 目标估计 / 火球和滚木"]
    E -->|"模型无关 GameState"| B["统一 Policy 策略接口<br/>① CRBAB 规则基线<br/>② KataCR (WSL2 JAX)<br/>③ FirstLight_CR (PyTorch)"]
    B -->|"选卡 + 落点"| H["主控与安全熔断<br/>runner.py / confirmation.py"]
    H -->|"ADB 点击"| M
    E -.-> R["录像归档与离线评测<br/>runs/ · vision_eval · m5_probe"]
    R -.-> V["M6 离线视觉实验<br/>YOLO11s / YOLO26s · 跟踪对照"]
```

---

## 2. 当前项目进度（M0 → M6）

| 里程碑 | 核心目标 | 关键成果与验收数据 | 状态 |
|---|---|---|---|
| **M0 环境与基建** | 运行环境、模型校验、网络直连 | MuMu 6.8.21 Android 12 (`127.0.0.1:16384`, 720×1280)；Null's Royale `16.635.1`；13 个 OpenVINO 模型与 ADB SHA-256 校验；Clash 进程直连降延迟 | ✅ 完成 |
| **M1 高帧采集与标定** | 60 FPS 抓屏与 MuMu 布局校准 | 实现 `scrcpy v5.1` 协议解析 + PyAV 解码（60 FPS）；完成 MuMu 全屏坐标与 16 级塔血标定 | ✅ 完成 |
| **M2 自动对局闭环** | 无人值守完整对局 + 安全熔断 | 自动匹配→出牌→结算退回大厅，内置切窗停止/过期帧跳过/超时熔断；CRBAB 规则基线连续 5 局零报错（111/112 确认，0 超时） | ✅ 完成 |
| **M3 首个神经网络接入** | 统一 `Policy` 接口 + KataCR 接入 | 搭建 WSL2 RTX 4090 GPU 持久化推理桥，接入 KataCR `StARformer_3L__step50`（稳态前向 p50 15.4 ms，+86 MiB VRAM）；定位并修复塔视觉中心坐标与 MuMu 预览框偏差 | ✅ 工程通过（旧权重冻结） |
| **M4 通用视觉底座** | 解决残血/开局误判，支持多卡组 | 国王塔残血命中从 `0/11 → 10/11`（`703/573/27` 9/9 命中）；开局动画防抖拦截误判；双证据出牌确认（空槽+扣费）；小数圣水误差从 `0.413 → 0.038` 费；支持 `--deck hog26 / logbait / giant` 与普通/觉醒/英雄形态解耦 | ✅ 正式签收 |
| **M4.5 追踪与超时增强** | 服务强决策模型的关键感知 | 点 Battle 匹配等待超时放宽至 30s（未知界面保持 15s）；新增 `OpponentTracker`（对手公开卡池/轮转/圣水估算）与跨帧 `entity_id` + RGB 血量比例估计 | ✅ 完成 |
| **M5 FirstLight_CR 接入** | 接入开源多卡组强模型并实机验证 | 接入 `FirstLight_CR`（`General` 与 `Active IL` 双权重，GPU 端到端 p95 12.8–16.3 ms，156 MiB VRAM，合法率 100%）；完成 5 段录像离线抗噪消融与首批实机直播验证 | 第三阶段已实测，见第 7 节 |
| **M6 视觉升级** | 血条与等级徽标检测、跨帧身份关联 | R3 正确归属读出率 57.74%，直接归属准确率 81.66%，血量平均绝对误差 1.72 个百分点 | [独立验收未通过](docs/M6_ACCEPTANCE.md) |

---

## 3. 四策略实机与离线对比实测

### 3.1 第一阶段离线 5 段录像横向对比（2,114 个共同决策点）

| 指标 | CRBAB（规则） | KataCR（JAX） | FirstLight `General` | FirstLight `Active IL` |
|---|---:|---:|---:|---:|
| 等待率 | 92.34% | 27.29% | 91.30% | 93.00% |
| 综合合法率（圣水+落点） | 100% | 70.85% | **100%** | **100%** |
| 端到端推理 P50 / P95 | 0.31 / 0.84 ms | 19.36 / 21.33 ms | **11.51 / 16.26 ms** | **10.89 / 12.83 ms** |
| 运行异常率 | 0% | 0% | 0% | 0% |

### 3.2 早期实机表现速览（M4 视觉底座 + 2.6 速猪）

- **`CRBAB` 规则基线**：实机 3:1 速推三冠（49.4 秒，8/8 出牌全确认）；M4 回归局 27/27 出牌全确认，读屏 p50 31 ms。
- **`KataCR`（换上 M4 新眼睛后）**：面对 16/17 级满级对手缠斗 166.5 秒并首次拆掉满级公主塔（1:3 负，8 张卡全部用齐，29/30 确认）。
- **`FirstLight Active IL`（实机首秀）**：面对满级 16 级对手硬守满常规 3 分钟拖进加时赛（207.8 秒，0:1 惜败，33/33 出牌全确认，含 4 次加农炮与 7 次火枪防守拉扯）。
- **FirstLight General 首局**在默认 `argmax` 下 0 比 3 落败，12 次出牌全部确认，后半局长时间满费等待。当时五场单位血量覆盖率为 41.3%。离线移除血量后，79.8% 的活跃决策发生变化。该实验表明模型对血量敏感，无法单独解释实战失利。

### 3.3 测试记录

- R4 提交前，195 项项目测试和 196 项上游回归测试通过。
- 三套卡组验收时，55 项 M6 专项测试通过。实机切换还需满足[识别和时延要求](docs/M6_ACCEPTANCE.md)。
- R4 提交前，模型与环境检查 `python -m royale doctor` 和两个环境的 `pip check` 均通过。

---

## 4. 目录结构说明

```text
RoyaleMind/
├── ARCHITECTURE.md          # 技术架构、环境和复现步骤
├── docs/
│   ├── M6_ACCEPTANCE.md     # 三套卡组独立验收与实机切换条件
│   └── archive/m6/          # 历史基准、冻结规则与复核记录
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
│   ├── deployments.py       # FirstLight 双牌复核与逐张确认历史
│   ├── combat.py            # 角色基础属性与攻击目标推断
│   ├── projectiles.py       # 火球和滚木的跨帧识别
│   ├── hp_eval.py           # 可见血条、归属和比例误差评测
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
│   ├── m6_*.py              # 视觉数据准备、训练、评分与跟踪对照
│   └── __main__.py          # CLI 入口（doctor / probe / capture / run / replay / evaluate）
├── tests/                   # 本地单元与回归测试
├── vendor/                  # (git ignored) 外部只读上游依赖：crbab / katacr / firstlight / scrcpy
└── runs/                    # (git ignored) 实机录像与离线评测产出
```

---

<a id="quick-start"></a>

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

## 6. M5 第二阶段实测与复现（历史基线）

General 与 Active IL 继续使用原预训练权重。KataCR 用于回归检查。保留默认 `argmax`，传入 `--sample --seed 42` 可按模型分布采样。切换卡组时先在游戏中选中对应卡组，再指定 `--deck hog26`、`giant` 或 `logbait`。

- **单位血量**在原五场的 7,441 条观测中，覆盖率从 41.3% 提至 52.0%。其中 3,093 条直接读屏，774 条来自短期缓存。敌方单独统计从 38.2% 提至 48.6%。无可靠证据时保留未知，距离 80% 仍有差距。
- **独立抽查**取自新排位的 20 帧。Gemini 标出 41 个可判定敌军，其中 15 条血条可见。旧版直接读到 4 条，新版读到 11 条，归属全部正确，血量比例平均绝对误差约 6 个百分点。未把参与调参的样本计入。
- **战场信息**增加攻击目标估计、火球和滚木轨迹，修复特殊塔兵布局下的敌塔读数。其它法术与拥挤场景仍有缺口。
- **七场同帧对照**中，固定种子 42 采样后，General 最长连续满费等待从 38.8 秒降至 27.4 秒，Active IL 从 13.2 秒降至 1.6 秒。General 仍有长时间等待。
- **实机验证**覆盖两套权重和三副卡组。后两局速猪采样排位均以 3 比 0 获胜，General 双方公主塔同血量，Active IL 对手塔血量较低。对局数量有限，不能据此估算胜率。

本机保留七场原始录像、对应权重与标注时，可运行以下命令。详细数据及限制见 [第二阶段验收](ARCHITECTURE.md#m5-第二阶段验收)。

```powershell
python -m royale.m5_frames --extended
python -m royale.m5_probe --extended
python -m royale.m5_probe --extended decks
python -m royale.hp_eval runs/gemini/final_holdout.jsonl --events
```

## 7. M5 第三阶段进度

- **单位血量**增加窄条、受击闪光和短暂遮挡补读。原五场覆盖率从 52.0% 提至 52.6%。七场原图合计多出 195 次当前帧直接读数，其中 156 次替代缓存。新盲标集两版均检出 17 / 19 条可见敌方血条，24 个无条样本均未误报。
- **双牌部署**已支持首张确认后再次检查第二张。模型上一动作按确认结果记录，等待决策保持原样。两套原始权重均通过模拟回执测试。MuMu 训练营另用预设骷髅兵和野猪验证真实触控与扣费。
- **复测**可按 [第三阶段验收](ARCHITECTURE.md#m5-第三阶段验收) 在独立目录重读录像，保留上一轮基线。

```powershell
python -m royale.m5_frames --extended --output runs/m53_frames
python -m royale.hp_eval runs/gemini/m53_blind.jsonl --events
python -m royale.m5_probe deployments
```

<a id="m6-results"></a>

## 8. M6 视觉升级

### 三套卡组独立验收

| 指标 | M5.3 | M6 冻结候选 | 目标 |
|---|---:|---:|---:|
| 正确归属读出率 | 50.63% | 57.74% | ≥95% |
| 直接归属准确率 | 77.07% | 81.66% | ≥99% |
| 血量平均绝对误差 | 3.22 个百分点 | 1.72 个百分点 | ≤5 个百分点 |
| 实时决策 P95 | 321.13 ms | 321.90 ms | 增幅 ≤10% |

两套视觉在同一批画面上并行生成建议。飞桶局有 3 帧仅 M6 超过 350 ms，未满足零新增超限要求。下一步优先复核未关联单位、漏读和实时排队。详见[逐局赛果、盲标口径及复核记录](docs/M6_ACCEPTANCE.md)。

<a id="m6-development"></a>

### 首轮开发集诊断（200 帧）

**YOLO26s 在定位上领先，YOLO11s 在本机推理更快。** 两款检测器都从官方权重开始微调，识别单位主血条和等级徽标。实机继续使用 M5.3。General、Active IL、KataCR 的权重和自主等待逻辑保持不变。

#### 数据与口径

18 局录像按整局拆分，8 局用于训练（800 帧），2 局用于验证（200 帧），另 8 局用于诊断（200 帧）。训练和验证使用自动标注。两组 Gemini 分别盲标并复核 100 张诊断图，共标出 411 条可见单位血条，其中敌方 130 条。8 帧与旧标注重叠，本组只用于开发诊断。

| 方法 | 定位命中 | 读数与阵营命中 | 单位匹配后命中 | 其中敌方命中 | 血量平均绝对误差 | 推理 P50 / P95 |
|---|---:|---:|---:|---:|---:|---:|
| M5.3 单帧 | 331 | 328 | 289 / 411（70.3%） | 104 / 130（80.0%） | 5.04 个百分点 | 未计 |
| YOLO11s | 380 | 366 | 337 / 411（82.0%） | 111 / 130（85.4%） | 4.20 个百分点 | 21.08 / 23.29 ms |
| YOLO26s | 392 | 379 | 342 / 411（83.2%） | 113 / 130（86.9%） | 4.29 个百分点 | 43.52 / 49.05 ms |

- 三条路径使用同一批历史单位和匹配规则。表中“单位匹配后命中”要求输出血条的位置和阵营与标注一致。没有标出所有士兵的身份，因此该指标无法衡量血条是否配给了正确的兵，也不能直接与第 7 节含缓存的全场血量覆盖率比较。
- 旧版定位阶段包含阵营约束，两个 YOLO 模型在读数阶段才判定阵营。血量误差只计有比例标注的最终命中框，样本数依次为 289、336、341。推理耗时仅包含模型前向，测试时显卡还有其他负载。
- YOLO26s 的 379 条有效候选中有 37 条未能在匹配后命中。后续独立验收增加了单位身份核对，因此不能直接比较两组命中率。

### 跨帧跟踪

8 局、4,884 帧回放中，底层编号连续时的上层换号从 829 次降至 3 次。缓存血量来自另一底层编号的记录从 64 条降至 0 条，缓存总量从 1,222 条降至 1,214 条。这里衡量两层跟踪的一致性，底层本身仍可能换号。普通蝙蝠、骷髅优先评估数量、位置和存活状态。

[训练配置、原始指标定义、复现命令与本地权重校验](ARCHITECTURE.md#m6-vision) · 仓库提供源码和测试，录像、标注与模型权重保存在本地。
