# 实验 07：推 T，三条路线各跑一遍

桌上有一块灰色的 T，你控制一个圆点，把它推到绿色的位置上。

就这一道题，让三种模型各做一遍。你能亲眼看到[第 3 章](../../docs/guide/03_决策.md)说的三条路线，想事情的方式有多不一样。全程在自己电脑的仿真里，不需要机器人，也不需要训练。

![三种做法](../../docs/assets/three.gif)

## 先跑起来

第一步不用下载权重，看人推一遍：

```bash
cd labs/07_push_t
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python run.py human
```

动图会存到 `outputs/human.gif`。然后挑一条路线：

| 路线 | 下载 | 跑一局 | 权重多大 |
|---|---|---|---|
| 世界模型 | `python -m push_t.get world` | `python run.py world --task 12` | 72 MB |
| 直接出动作 | `python -m push_t.get direct` | `python run.py direct` | 1.05 GB |
| 动作加画面（WAM） | `python -m push_t.get wam` | `python run.py wam --dream` | 1.31 GB |

建议从世界模型开始，它最小。Hugging Face 连不上时，在命令前面加 `HF_ENDPOINT=https://hf-mirror.com`。WAM 的权重只放在 Google Drive 上。

需要 Python 3.10 以上。下面的数字都来自一台 M5、24 GB 内存的 Mac。代码也支持 NVIDIA 显卡，但没有实测过。

## 三种模型各在想什么

### 直接出动作：Diffusion Policy

![从噪声到走法](../../docs/assets/direct.gif)

看最近两帧画面，从一团噪声里一步步去噪，得到接下来的走法。执行 8 步，再看一眼，再来一遍。去噪 100 步，想一次约 5 秒。

它从头到尾没有预测过「推了会怎样」。它学的是：人看到这样的画面，手会怎么动。

代码在 [`push_t/direct.py`](push_t/direct.py)。

### 世界模型：LeWorldModel

![三百个候选收成一条](../../docs/assets/world.gif)

它不会直接给动作，只会回答一个问题：**照这样走，画面会变成什么样？** 而且答案不是一张图，是 192 个数。

所以要自己动手挑：撒 300 种走法，让它在脑子里各走一遍，留下结局最像目标的 30 种，围着它们再撒。30 轮之后，300 种收成了一条。想一次约 2.5 秒，管 25 步。

代码在 [`push_t/world_model.py`](push_t/world_model.py)，挑动作的 `plan` 只有十几行，值得读一遍。

### 动作加画面：UVA

![先预测，再执行](../../docs/assets/wam.gif)

训练时，动作和之后的画面放在一起学。用的时候有两种选择：

- 只要动作：一次约 1 秒。
- 连未来画面一起要：一次约 5 秒。

同一份权重，`--dream` 加不加都能跑。[五讲的第 5 讲](../../docs/world_models/05_长出一只手.md)问「干活时到底要不要画出未来」，这里可以自己试。

代码在 [`push_t/wam.py`](push_t/wam.py)。

## 成绩

**从头推到底。** 20 个随机起点，三种模型完全一样。300 步以内盖住目标 95% 以上，算做成。

| 路线 | 做成 | 平均最高盖住 |
|---|---|---|
| 动作加画面，UVA | 18 / 20 | 96% |
| 直接出动作，Diffusion Policy | 15 / 20 | 91% |
| 世界模型，LeWorldModel | 0 / 20 | 32% |

**短题。** 世界模型换一种考法：目标是人推了 25 步之后的样子，给它 50 步去够。这是它论文里的考法，一共 50 道。

| 做法 | 做成 |
|---|---|
| 世界模型 | 44 / 50 |
| 随机乱动 | 4 / 50 |
| 不动 | 0 / 50 |

两张表放在一起看，才看得懂世界模型。**目标近，它很准；目标远，它就不会了。**

它一次只往前想 25 步，挑「25 步之后最像目标」的走法。从头推到底常常要一两百步，中间还得先绕到 T 的另一边。绕路的头 25 步，看起来离目标更远，就不容易被它选中。

那沿途给它几张中间画面呢？拿 10 段人工示范的起点和终点来试，步数上限一样：

| 给世界模型看什么 | 到达终点 |
|---|---|
| 只给终点画面 | 0 / 10 |
| 每 25 步给一张中间画面 | 5 / 10 |

同一个模型，同一份权重，只是把远路切成了近路。[五讲的第 2 讲](../../docs/world_models/02_不画像素也能规划.md)里，V-JEPA 2-AC 抓放杯子也是分段给子目标照片。这些中间画面从哪来，是这条路线的一个真问题。

用这些命令可以重跑：

```bash
python run.py wam --games 20
python run.py direct --games 20
python run.py world --full --games 20
python run.py world --games 50
python guide.py --games 10
```

## 几个容易看走眼的地方

- **95% 是一条很严的线。** 训练用的 206 段人工示范，录到最后一帧时，盖住面积的中位数是 85%，没有一段超过 95%。前两种模型一共有 7 局没做成，其中 5 局也盖住了 90% 以上。
- **20 局太少，只能看个大概。** 差两三局不说明谁更好。
- **这里没有语言指令。** 目标永远是推到绿色位置，所以 Diffusion Policy 严格说不是 VLA。它和 VLA 出动作的方式一样，少的是「听懂你要什么」。想看带语言的，去[实验 05](../05_finetune_lingbot/README.md)。

## 试一试

1. `python run.py direct --games 10 --rounds 10`：去噪从 100 步减到 10 步，还推得到吗？想一次从 5 秒变成 0.5 秒。我们跑出来是 6 / 10，100 步时同样 10 局是 7 / 10。
2. `python run.py world --task 24`：一道它做不成的短题，看它卡在哪。
3. `python run.py world --full`：看世界模型面对远目标时停在哪。再跑 `python guide.py`，看给了中间画面之后有什么不同。
4. `python run.py wam --dream`：找一处梦和现实对不上的地方，看下一次它有没有纠正过来。
5. 打开 `push_t/world_model.py`，把 `samples=300` 改成 60，再跑 `python run.py world --games 10`，看少撒几种走法会丢几道题。我们跑出来从 10 / 10 掉到 5 / 10。

## 文件

| 文件 | 是什么 |
|---|---|
| `run.py` | 入口 |
| `push_t/env.py` | 桌子、T 和物理，三条路线共用 |
| `push_t/direct.py`、`world_model.py`、`wam.py` | 三种模型，一个文件一种 |
| `push_t/get.py` | 下载权重并核对 |
| `guide.py` | 世界模型走远路的对照 |
| `human.json`、`tasks.json`、`waypoints.json` | 一段人工示范，50 道短题，10 段远路和沿途画面 |

来源、版本和许可证见 [UPSTREAM.md](UPSTREAM.md)。
