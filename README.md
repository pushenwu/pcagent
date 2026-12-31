# pcagent — 读屏 · 推理 · 操作电脑

本地 Python 工具：截屏 → OCR 读屏（带坐标）→ 推理决策 → 鼠标键盘执行，循环直到任务完成。
专为 Windows 桌面设计，内置《杀戮尖塔》专用引擎（本地启发式 + 大模型两种模式）。

## 模块

| 文件 | 作用 |
| --- | --- |
| `pcagent/screen.py` | mss 截屏（物理像素）、按标题找窗口、坐标网格 |
| `pcagent/ocr.py` | RapidOCR + Windows OCR（winocr）双引擎，带坐标、放大识别、按行归并 |
| `pcagent/input.py` | SendInput 鼠标键盘：扫描码按键（兼容 DirectInput 游戏）、拖动、滚轮、Unicode 打字、窗口置前、按文字点击、窗口相对坐标 |
| `pcagent/brain.py` | 调用 Anthropic 兼容接口模型，把屏幕文字转成 JSON 动作 |
| `pcagent/agent.py` | 观察→推理→执行 循环，带历史、画面变化检测、F8 急停 |
| `pcagent/games/sts_model.py` | 战斗状态与出牌结算（力量、易伤、虚弱、多段、AOE、能量） |
| `pcagent/games/sts_cards.py` + `cards.json` | 355 张卡的属性库（伤害/格挡/易伤/虚弱/力量/抽牌/加费），OCR 卡名模糊匹配 |
| `pcagent/games/sts_planner.py` | 回合出牌规划：束搜索 + 局面评分（掉血惩罚、敌方剩余血量） |
| `pcagent/games/sts_ocr.py` | 从 OCR 文本里解析能量、手牌、敌人血量、结束回合按钮并记下点击锚点 |
| `pcagent/games/sts_controller.py` | 启发式控制器：每一动重新读屏，算牌，点牌、点敌人或结束回合 |
| `pcagent/games/sts_sim.py` | 简化战斗模拟器（抽牌堆/弃牌堆/能量/敌方意图），生成训练数据与评估 |
| `pcagent/games/attention_net.py` | 注意力网络：token 化 Transformer（CLS/玩家/手牌/敌人），三个头（价值/出牌/目标） |
| `pcagent/games/attention_planner.py` | 价值网络引导的束搜索（全局优化）+ 可选启发式混合 |
| `tools/train_attention.py` | 启发式自对弈采样 → 训练 attention.pt |
| `tools/eval_attention.py` | 对比 heuristic / attention / 混合 的胜率与回报 |
| `pcagent/games/slay_the_spire.py` | 大模型模式用的提示词与状态摘要 |
| `tools/build_cards.py` | 从开源卡牌数据集重建 `cards.json` |

## 依赖与配置

```bash
pip install -r requirements.txt
```

模型走环境变量（已在本机配好）：`ANTHROPIC_BASE_URL` / `ANTHROPIC_MODEL` / `ANTHROPIC_API_KEY`。

## 用法

```bash
# 训练注意力网络（可选，已生成 attention.pt）
python tools/train_attention.py --episodes 1200 --beam 24 --epochs 25
python tools/eval_attention.py

# 看屏幕
python -m pcagent shot --out shot.png --grid 100
python -m pcagent ocr                                  # RapidOCR
python -m pcagent ocr --engine windows                 # Windows 自带 OCR（更快）
python -m pcagent ocr --engine both --scale 1.5        # 双引擎合并，放大识别小字
python -m pcagent windows                              # 列出可见窗口

# 直接控制
python -m pcagent act click 1200 700
python -m pcagent act clicktext "结束回合"               # 识别文字并点击
python -m pcagent act focus "Slay the Spire"           # 把窗口切到前台
python -m pcagent act click --window "Slay the Spire" 800 600   # 窗口内相对坐标
python -m pcagent act drag 100 100 300 300
python -m pcagent act type "你好"
python -m pcagent act key enter
python -m pcagent act hotkey ctrl s
python -m pcagent act scroll -3

# 大模型循环
python -m pcagent run "打开记事本，输入 hello，然后不保存关闭" --max-steps 6 [--dry-run]

# 《杀戮尖塔》
python -m pcagent play --engine heuristic --max-steps 60   # 本地读状态 + 束搜索出牌
python -m pcagent play --engine attention --max-steps 60   # 注意力价值网络引导的束搜索
python -m pcagent play --engine llm --max-steps 30         # 大模型看文字/坐标决策（适合非战斗界面）
```

**急停**：任何时刻按住 `F8`。

## 出牌算法（heuristic）

1. `sts_ocr.parse_state` 从 OCR 里抽状态：左下角能量 `3/3`、玩家血 `80/80`、敌方血 `48/48`、底部手牌名（按 `cards.json` 模糊匹配）、右下角"结束回合"。
2. `sts_planner.plan_turn` 对这个回合做**束搜索**（beam=64）：枚举合法出牌顺序与目标，模拟易伤/虚弱/力量/多段/AOE 的结算，评估函数 `-掉血×3 - 敌方剩余血量×0.55`，返回最优序列。
3. `sts_controller` 每出一个动作就重新截屏解析（手牌位置会变），没有可打的牌就点结束回合。

## 注意力网络（全局优化）

`attention_net.py` 把一局战斗变成 token 序列 `[CLS, 玩家, 手牌 ×N, 敌人 ×M]`，每个 token 是一组标量特征（费用/伤害/段数/格挡/易伤/虚弱/力量/能量 / 血量/格挡/意图…），经 3 层 pre-norm Transformer（d=64，4 头）做**多层互通**：手牌 token 之间互相看、手牌↔敌人交叉看、玩家状态看全部。输出三个头：

- **价值头**：预测最终剩余血量比例（胜）或 -1（败），训练标签来自自对弈整局的终局回报 → 所以它是**跨回合的全局价值**，不是只算这一回合的伤害。
- **出牌头**：在可出的牌里给分布（模仿启发式规划器的选择）。
- **目标头**：给敌人一个分布（打谁）。

`plan_turn_attention` 用这个价值网络给束搜索的叶节点打分（全局优化），`heur_weight` 可把手写启发式评分混进来。

### 两种训练方式

| 方式 | 脚本 | 模型 | 说明 |
| --- | --- | --- | --- |
| 模仿学习 | `tools/train_attention.py` | `attention.pt` | 用启发式规划器的动作做监督（出牌/目标交叉熵）+ 终局回报回归 |
| **PPO 自对弈** | `tools/train_ppo.py` | `attention_ppo.pt` | 网络自己采样打（带「结束回合」动作头），GAE + clip 更新，奖励 = 胜局剩余血量比例 / 败局 -1 |

`python -m pcagent play --engine attention` 默认加载 `attention_ppo.pt`，用训练好的策略头贪心出牌（`greedy_policy_plan_fn`）。评估脚本 `tools/eval_ppo.py`。

## 读图引擎

- **RapidOCR**（onnxruntime，离线，PP-OCR 模型）：默认，支持 `--scale` 放大。
- **Windows OCR**（`winocr` 包 → Windows.Media.Ocr，系统自带，速度快）：`--engine windows`。
- `--engine both` 会合并去重两者的结果。

参考的开源项目（未直接拷贝代码，只借鉴思路）：
- [ForgottenArbiter/CommunicationMod](https://github.com/ForgottenArbiter/CommunicationMod) — 游戏内 mod，直接把状态 JSON 喂给 AI（若装游戏强烈建议配合使用，比 OCR 准）
- [ifree/STSAgent](https://github.com/ifree/STSAgent)、[Colitify/slay-the-spire-copilot](https://github.com/Colitify/slay-the-spire-copilot) — 基于 MCP 的杀戮尖塔 AI 玩法
- [xLychee/spire-bot](https://github.com/xLychee/spire-bot) — 状态模拟 + ONNX 模型打分
- [learncodebygaming/pydirectinput](https://github.com/learncodebygaming/pydirectinput) — 扫描码方式 SendInput，本工具的按键实现参考了它的做法
- [GitHub30/winocr](https://github.com/GitHub30/winocr) — Windows.Media.Ocr 的 Python 封装
- [latioswang/sts](https://github.com/latioswang/sts) — 全角色卡牌数据（`cards.json` 由它生成）
