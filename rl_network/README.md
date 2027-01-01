# RL 网络的整体结构

这份文件介绍我们的调度方法 J：它由哪几部分组成，各部分怎么训练，调度时怎么配合。尺寸和设置都按 2027 年 1 月 1 日的代码核对过。

## 1. 一句话概括

工厂用 wind 和 PV 发电，制 H2，存进 tank，再合成 methanol。每个小时要决定：methanol 开多大、开几个电解 modules。

J 由两个网络和一个工厂模型组成：

- **Forecast network** 给出以后 48 小时可能的天气，有多条 trajectories。
- **Value network** 估计 48 小时以后，tank 里剩下的 H2 还值多少钱。
- **工厂模型** 按物理规则算出每个动作的成本和结果。它是写好的公式，不需要训练。

**前 48 小时由 trajectories 负责，48 小时以后由 value network 负责。**

## 2. 整体流程（每小时一次）

```
过去的 wind 和气象图
        |
        v
Forecast network  ->  256 条 wind trajectories，配上 sun
        |
        v
合并成 16 条，每条有自己的概率，用前 48 小时
        |
        v
每条的终点：value network 估计剩下的 H2 以后值多少钱
        |
        v
从第 48 小时往回，逐小时算每个动作的成本
        |
        v
按概率加权，选总成本最低的动作，只执行当前这一小时
        |
        v
下一小时，看到新的真实天气，重新来一遍
```

J 没有单独的 policy network。动作是比较成本后选出来的，不是网络直接输出的。

## 3. Forecast network：前 48 小时

代码：`rl1/outlook3.py`、`rl1/path72c.py`、`rl1/p15.py`、`rl1/reduce.py`

| 步骤 | 输入 | 结构 | 输出 |
|---|---|---|---|
| 气象图模块 | 过去 1、3、6、12、24 小时的欧洲气象图（两个方向的 wind、海平面气压），加本站过去的 wind | CNN，6 个 residual blocks，128 channels | 以后 24 小时逐小时的平均 wind，和以后 7 天的每日情况 |
| Trajectory 生成 | 上一步的结果、本站自己的预测、最近 6 小时的 wind、时间、随机噪声 | 1D CNN，4 层 dilated convolution，96 channels | 256 条逐小时的 wind trajectories |
| 配上 sun | 每条 trajectory 的 wind 和季节 | 不是网络，从 2001–2004 年的真实日子里挑相近的 | 每条 trajectory 的 PV |
| 合并 | 256 条 | 不是网络，是 scenario reduction | 16 条和各自的概率 |

- 只用过去的数据，不用外部的天气预报。
- Trajectories 生成后不再修改。合并时只挑选和加权，累计缺电最多的那一条一定保留。
- 程序实际生成 72 小时，J 只用前 48 小时。
- 250 个合成年没有气象图，所以那里只用本站过去的 wind 做预测。

## 4. Value network：48 小时以后

代码：`rl1/vnet.py`、`rl1/qpred.py`

**它回答的问题：** 如果现在 tank 里有这么多 H2，以后还要花多少钱？多存 1 kg 能省多少？

| 部分 | 内容 |
|---|---|
| 输入 1 | 刚过去 48 小时的 wind 和 PV，加上小时和季节，共 48 × 6 个数 |
| 输入 2 | plant 的 5 个大小：wind、PV、modules、battery、tank |
| 天气编码 | Transformer，3 层，4 个 heads，宽度 128 |
| 合并 | 天气编码和 plant 大小一起进 MLP，得到 64 个系数 |
| 输出 | 64 个系数乘 64 个学到的基函数，得到一整张价值表 |
| 参数量 | 约 55 万 |

**价值表有四个方向：** tank 存量 48 档、methanol 负荷 6 档、开着的 modules 5 档、每吨 methanol 的缺货价 6 档。一次算出全部 8,640 个状态的价值。

**输入里没有以后的天气。** 在 trajectory 终点使用时，“刚过去的 48 小时”就是这条 trajectory 上的 48 小时。

## 5. Value network 怎么训练

代码：`rl1/design/et34.py`、`rl1/fast.py`

**7 天只出现在训练里。它是已经发生过的训练天气，不是预测。**

1. 随机取 32 段 7 天的训练天气，每段配一个随机大小的 plant。
2. 从第 7 天往回，逐小时算。每个状态的动作由当前的 value network 选，选的时候看不到后面的天气。
3. 花的钱按这段天气真正发生的情况来记。
4. 7 天以后的成本，用 value network 自己较慢更新的旧版本来估。所以它学到的是长期价值，不只是 7 天。
5. 让网络的估计靠近算出来的结果，然后重复。

这是 RL 里的 value iteration 思路：网络靠自己的决定和后果来学习。工厂模型是已知的，所以属于 model-based RL。它没有看过 LP 或 teacher 的动作，不是模仿学习。

**Loss 是 MSE。** 比的是相邻两个状态之间的价值差，例如“多存一点 H2 能省多少钱”，因为选动作只需要知道差别。三项的权重是：H2 为 1，methanol 负荷为 0.02，modules 为 0.005。

### 三个版本

| 版本 | 训练用的天气（1981–2004） | 训练步数 | MSE，1999–2004 | MSE，2005–2015 |
|---|---|---|---|---|
| A | 真实 24 年 | 1,500 | 0.203 | 0.218 |
| B（主版本） | 真实 24 年 + 480 合成年 | 2,500 | 0.191 | 0.203 |
| C | 真实 24 年 + 1,200 合成年 | 2,000 | 0.189 | 0.204 |

- 1999–2004 这一列由只用 1981–1998 训练的网络算出，用来决定训练多少步。2005–2015 这一列由用全部 24 年训练的正式网络算出。
- MSE 先除以固定的数再平方，没有单位，也不是百分比。网络看不到以后的天气，所以不会降到 0。
- 每个版本只训练了一次。

## 6. 两个网络怎么配合

代码：`rl1/fuse.py`、`rl1/cfit.py`

1. Forecast network 给出 16 条 48 小时的 trajectories 和概率。
2. 在每条的第 48 小时，value network 给出所有状态的价值，作为终点。
3. 从终点往回算。每一小时比较所有动作：这一小时的成本，加上之后的成本。
4. **计划里不能偷看：** 真实调度时，我们不知道会走哪一条 trajectory。所以在计划的每一小时，选动作要参考当时还分不清的那些 trajectories，而不是假设已经知道是哪一条。
5. 回到当前这一小时，按 16 条的概率加权，选出动作。

**为什么两个都需要：**

- 没有 value network，J 会以为 48 小时以后 H2 不值钱，就倾向于把 tank 用空。
- 没有 trajectories，只用 value network，成本明显更高：在 plant 602、2005–2015 年，operating cost 是 160.6 USD/t，J 是 142.0 USD/t（B 版）。

## 7. 动作和固定规则

代码：`rl1/grid.py`、`rl1/sim.py`

| 内容 | 怎么决定 |
|---|---|
| Methanol 负荷 | J 每小时选 |
| 开几个 modules、几个保持 warm | J 每小时选 |
| Battery | 固定规则：有多余的电就充；只在维持最低负荷和必需的电解时才放 |
| 每吨 methanol 的缺货价 | 事先算好的表：5,000 USD/t 乘以今年完不成产量的概率 |

## 8. 和两种 LP 的区别

代码：`lp_baselines/roll6.py`、`lp_baselines/scen_v14.py`

| | 看几条预测 | 窗口以后的 H2 价值 | 每小时怎么选动作 | Battery |
|---|---|---|---|---|
| rolling LP | 1 条，256 条的平均 | 一张固定的表，按 tank 存量分 5 档 | 解一个 LP | LP 自己决定 |
| scenario LP | 和 J 相同的 16 条，48 小时 | 同一张固定的表 | 解一个 LP | LP 自己决定 |
| J | 16 条，48 小时 | value network，随天气、季节和 plant 大小变化 | 从后往前逐小时比较动作 | 固定规则 |

LP 的那张表也是只用训练年份（1982–2004）定出来的。

J 和 scenario LP 在考试十年里成本持平（J 低 0.3 USD/t，小于约 0.5 的计算精度），都比 rolling LP 便宜约 8 USD/t。

## 9. 每个模块在 repo 里的位置

路径都从 repo 的根目录算起。

| 模块 | Relative path | 主要的 class 或 function |
|---|---|---|
| 下载气象图 | `rl1/maps_get.py` | |
| 气象图模块（CNN） | `rl1/outlook3.py`，基础结构在 `rl1/outlook2.py` | `Net2`，`NetA` |
| 本站自己的预测 | `rl1/p15deg.py` | |
| 生成 wind trajectories | `rl1/path72c.py`，基础结构在 `rl1/path72.py` 和 `rl1/path72b.py` | `Head3` |
| 给 trajectories 配 sun | `rl1/design/clean34.py` | `W34.sun` |
| 256 条合并成 16 条 | `rl1/reduce.py` | `reduced` |
| Value network 的结构 | `rl1/vnet.py`，天气编码在 `rl1/qpred.py` | `VNet`，`QPred` |
| 训练 value network（A、B、C）和算 MSE | `rl1/design/et34.py` | `train`，`error` |
| 训练时从后往前算 | `rl1/fast.py` | `sweep`，`plan`，`walk` |
| J：两个网络的配合 | `rl1/fuse.py`，基础结构在 `rl1/cfit.py` | `Roll`，`odds`，`least2` |
| 选当前这一小时的动作 | `rl1/grid.py` | `Grid.act` |
| 工厂模型 | `rl1/sim.py`，参数在 `rl1/params.py` | `Sim.step` |
| 缺货价的表、倒推和考试 | `rl1/design/play34.py` | `table`，`J`，`gen` |
| 年份划分和防止混用的检查 | `rl1/design/years34.py` | `guard` |
| Teacher | `rl1/fores.py`；入口是 `rl1/design/play34.py` | `foresight`；`teacher` |
| Rolling LP | `lp_baselines/roll6.py` | |
| Scenario LP | `lp_baselines/scen_v14.py` | |

## 10. 权重文件

都在 `rl_network/weights/out/` 下面，文件夹的结构和程序读取的位置一样。

| 文件 | 内容 |
|---|---|
| `batch6/Et34gall_u2500.pt` | **Value network B，主版本** |
| `batch6/Et34all_u1500.pt` | Value network A，只用真实年 |
| `batch6/Et34hall_u2000.pt` | Value network C，1,200 合成年 |
| `forecast/Q24.pt` | 建立 value network 时要读的天气编码起点，之后会被上面的权重盖掉 |
| `outlook/w3_g0.pt`、`w3_g1.pt`、`w3_g2.pt` | 生成 wind trajectories 的三个网络 |
| `c34/fuse34.pt` | J 的一个设置：计划里怎样区分不同的 trajectories |
| `c34/tab_*.pt`、`tabg_*.pt`、`tabh_*.pt` | 缺货价的表，分别对应 A、B、C；数字是 plant 编号 |
| `c34/steps*.json` | 每个版本的检查误差和选定的训练步数 |

**试着加载：** 在 repo 的根目录运行

```
cp -r rl_network/weights/out .
python -m rl_network.load_example
```

它会读入 A、B、C，并打印 tank 在不同存量时每 kg H2 的价值。

**这里没有的东西：** 气象图模块的权重（每个文件 99–143 MB，超过或接近 GitHub 单个文件 100 MB 的上限）、天气数据、合成年和预测文件。所以用这里的文件可以加载和查看 value network，但不能直接重跑整个考试。
