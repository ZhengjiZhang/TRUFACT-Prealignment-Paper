# SomaPrint：当前实现与数据流

这份文件保留原名以兼容已有链接，内容已从移植待办更新为实现说明。
代码核对基线见 [STATUS](../docs/STATUS.md)；主流程见 [ARCHITECTURE](../docs/ARCHITECTURE.md)。
本包起源于 Schnitzer Lab 的 `Soma-print_v1.33_Beta-main` MATLAB 实现，
当前是仓库内持续维护的 Python 源码，不是未修改的外部依赖。

## 1. 它解决什么问题？

预对齐先求全局镜像、尺度、旋转、平移；SomaPrint 接收已经在同一坐标系的细胞中心，
利用局部结构和距离给候选细胞对评分，迭代确定身份对应。
**`run_somaprint` 不在迭代中重新求全局变换。**
其输入仍依赖预对齐质量，因为候选近邻和距离权重都依赖对齐后的坐标。

入口：[iterative.py](iterative.py) 的 `run_somaprint(centroids1, centroids2, options, ...)`。
两组输入为 `(N,2)` 的 `(row,col)` 坐标，单位为目标图像像素。
`SomaprintOptions.scaled()` 把配置中的 μm 参数换成像素；pipeline 用拟合尺度推导目标像素标定。
没有 Streamlit 依赖，脚本和未来 Qt 可以使用相同接口。

## 2. 模块导航

| 模块 | 主要符号/数据 | 职责 |
|---|---|---|
| [options.py](options.py) | `SomaprintOptions`、`scaled` | 参数、验证、物理单位转换、预设 |
| [scoring.py](scoring.py) | 两轮评分函数、`_ScoringGeometry` | 候选近邻、相对向量、局部结构分数及距离权重 |
| [_scores.py](_scores.py) | `CandidateScores` | 候选列索引及分数，未保存位置按零处理 |
| [matching.py](matching.py) | `greedy_one_to_one_match`、`MatchingResult` | 全局贪心一对一配对及动态 second/third-best |
| [statistics.py](statistics.py) | `match_statistics_and_accept`、`MatchStatisticsResult` | 拟合、LR/posterior、cutoff 与接受配对 |
| [iterative.py](iterative.py) | `run_somaprint` | 第一轮、锚点轮、停止、最终筛选 |
| [result.py](result.py) | `IterationRecord`、`SomaprintResult` | 轨迹、配对 ID、最终结果、曲线启发式、序列化 |
| [centroids.py](centroids.py) | 质心辅助函数 | 独立输入处理；主 pipeline 自己从 mask 提取质心 |
| [visualization.py](visualization.py) | 绘图辅助 | 曲线、分数分布、配对等通用绘图 |
| [validation.py](validation.py) | 验证辅助 | 合成/验证工具，不是主 pipeline 的 assessment 入口 |

## 3. 第一轮：从所有细胞的局部结构找初始配对

### 候选细胞与邻域向量是两层不同的筛选

- 每个 in-vivo 细胞只对 `num_comparisons` 个近邻 ex-vivo 候选计算分数；
  设为足够大可覆盖全部。全体细胞可以参与，但不是默认计算全部 `N_in × N_ex` 组合。
- 每个细胞用自身附近的 `n_vec1` 个邻居形成相对向量；ex-vivo 的邻域数量另受
  `foldexvivo` 影响。这些邻居不是全局变换候选，也不是已经确认的 anchor。

对一个候选细胞对 `(i,j)`：构造两组相对向量的距离矩阵，贪心选择不重复的向量对应，
取 `n_sum=max(1, round(n_vec1*p_sum1))` 项的平均差异 `d_bar`，基本分数为
`100/(1+d_bar)`，再乘细胞中心间的高斯距离权重。
因此分数同时反映局部形状与位置接近程度，不是单纯的细胞间距离。

第一轮只执行评分需要的前 `n_sum` 次向量贪心选择，不再计算随后不会用到的部分。
`n_vec1` 和 `p_sum1` 都是参数，不能把所需数量硬编码成 15 或 10。
计算距离时保存每行最小值及其第一列。删除一列后，仅重算最小值来自该列的行。
距离相同按原来的行、列顺序处理，求和次序保留。

## 4. 每一轮：细胞一对一匹配和统计筛选

### 4.1 细胞级贪心匹配

从当前可用分数中选最高的细胞对，然后占用对应行和列，继续选择，直到没有正分候选。
这是细胞身份的一对一约束，和上一节“一个候选内部的向量贪心”是两件事。
主流程的非负稀疏分数每行只把一个最大值放入堆。若堆顶所指的列已被占用，就重算
这一行的可用最大值再入堆。占用列只会降低其他行的最大值，因而有效堆顶仍是全局
最大值。同分时先取较小的行号，再取较小的列号。原始第二名的列号若受并列影响，
单独按原矩阵宽度恢复该行，并用 NumPy 原排序规则取列号。公开密集接口保留独立路径。

选择某一行时，还记录当时可用列中的第二/第三高分。
`secondbest_scores` 是**扣除先前已占用列后的动态第二名**；
`secondbest_scores_global` 则来自原始行。默认 H0 拟合用前者。
这些都不是预对齐短名单的 runner-up 变换。

### 4.2 三个分布分别来自哪里？

| 名称 | 来源 | 用途 |
|---|---|---|
| H | 最佳配对分数的双高斯 GMM 中均值较高的成分 | LR 的高分参考、posterior 的高分成分 |
| S / L | 同一 GMM 中均值较低的成分 | 最终低分后验概率；method=2 的 LR 分子 |
| second-best H0 | 动态第二名分数另拟合的单高斯 | method=1 的 LR 分子；实验 H/H0 分离度 |

这些都是分数的拟合模型，不是已知细胞身份真值。H0 与 S/L 的采样方式不同，
不应强制认为两者相等。统计函数即使使用 method=2，也仍执行 second-best 拟合。

每轮先产生候选一对一配对，再拟合 H0 与双高斯。
`gmm_filter >= 0` 时，还根据完整分数矩阵（含未存储的零）的均值/标准差做拟合前过滤。
只保留高于 `mean + gmm_filter * std` 的分数；默认 `0` 按均值过滤，负值才禁用。
少于 4 个候选、拟合失败、找不到合格 cutoff 等情况会记录 `fit_ok=False` 及原因。

### 4.3 中间轮 LR 与最终 posterior

令 `f_H`、`f_L` 为高/低 GMM 成分密度，`f_0` 为 second-best Gaussian；
`p_H`、`p_L` 为 GMM 权重。

- 中间轮：method=1 用 `LR(x)=f_0(x)/f_H(x)`；method=2 用 `f_L(x)/f_H(x)`。
- 最终轮后筛选：`P(low|x)=p_L*f_L(x)/(p_L*f_L(x)+p_H*f_H(x))`，
  始终使用同一个 GMM 的低成分，不随 method 切成 second-best Gaussian。
- 表中的 `pvalue` 是所选 null 的右尾概率诊断，不是当前接受判据，也不是整次配准的错误率。
  直接使用正态分布的 survival function 保留可表示的极小尾概率，避免 `1 - CDF` 的相减损失；
  method=1 对应 second-best Gaussian，method=2 对应 GMM 低分成分。

当前默认 LR 阈值和最终 posterior 阈值都为 0.05，参数定义在 `options.py`。
数值计算使用 `logpdf`、对数密度之差和 `logaddexp`，避免极小 PDF 比值伪造阈值。
普通尺度导出值在极端处可能为 0/inf；cutoff 判断使用未指数化的对数值。

**当前接受规则是单调的 score cutoff，而不是逐对检验 LR/posterior。**
`_accept_from_fitted_statistics` 在从所选 null 均值到 100（不含）的网格上搜索，
默认步长 0.001，取统计量严格低于阈值的最左网格位置；随后接受全部 `score > cutoff`。
“最左”指这个搜索区间内，不是整个实数轴。
即使高分尾部 LR/posterior 再升高，也不撤销高于 cutoff 的接受结果。
整个搜索区间均不合格时报告统计失败，而不是捏造一个 cutoff。

分块求值复用同一次 `np.arange` 生成的网格，每块最多 8,192 个位置。找到首个
合格位置即可停止。曲线可能先下降再上升，所以没有用单调性假设跳过网格点。

## 5. 后续轮：上一轮配对成为参考锚点

上一轮接受的 `(id1,id2)` 提供有身份对应的 anchor。
对每个 in-vivo 细胞，代码按距离选择 anchor 向量（当前实现跳过最近的一个），
再用这些 anchor ID 找到另一侧对应向量。
锚点较多时用 KD-tree 查询至所需前缀的下一名。包含被跳过项或边界的距离只要
有并列，该行就用原全排序。惩罚所需距离仍用原坐标按选中顺序重新计算。
因此向量之间已经一一对应，**无需第一轮的向量贪心**；细胞级贪心匹配仍会照常执行。

第二轮用 `n_vec2`，以后用 `n_vec3`；`p_sum2` 控制向量差异的保留比例。
基本分数仍基于 `100/(1+d_bar)`，还乘 anchor 距离惩罚和候选细胞中心距离权重。
输出中的 `score_raw` 在这些轮次已包含 anchor 惩罚，只是不含最后的中心距离权重。

然后在全体候选细胞对中重新配对、重新统计筛选。
**旧 anchor 并不被强制保留，也不是只增不减。** 下一轮 anchor 被本轮接受列表替换，
配对数量增长不保证配对身份稳定。anchor 不足则停止并记录原因。

## 6. 停止后为什么最终配对数还会变化？

当迭代号至少为 3 且达到 `nitermin`，若本轮数量 `< 上轮数量 × 1.05`，
代码标记收敛；另有 `nitermax` 上限和失败/用户停止路径。

正常结束时，最终筛选复用最后一次匹配表及拟合参数，改用 posterior 寻找 cutoff。
它不重新构造锚点分数、不重新拟合 GMM，也不额外增加一个迭代点。
LR 与 posterior 的 cutoff 可以不同，所以最终配对数可能增加或减少。
因此 `final_id1/2` 不能简单取最后一轮 anchor 列表替代。

## 7. 保留的数据与性能边界

| 阶段 | 保留什么 |
|---|---|
| 一次运行共享几何 | ex-vivo KD-tree、候选列索引、配置所需的距离权重 |
| 当轮评分 | `CandidateScores.columns/values/shape`；省略位置表示零 |
| 轮间状态 | 上一轮接受的配对 ID、最后统计结果；anchor 相关数据每轮重算 |
| `IterationRecord` | 数量、cutoff、GMM/H0 参数、配对表、ID、事件、失败原因、`statistics_ok` |
| `SomaprintResult` | 全部轮记录、最终 ID/表、停止状态与计时 |

`run_somaprint` 默认 `retain_score_matrices=True`，可保留每轮完整矩阵；
主 pipeline 显式设为 `False`，保留配对与统计信息，避免工作进程回传巨大分数矩阵。
公开评分函数仍可返回密集矩阵。少数浮点边界/并列顺序兼容路径也会临时构造密集数据。
`to_dict` 默认不导出分数矩阵。

评分使用 CPU Numba 内核和 KD-tree；目前 `backend="cuda"` 不是已完成的 SomaPrint GPU 实现。
绘图模块在访问 `somaprint.plots` 或 `somaprint.visualization` 时加载。
各轮结果的精确对照与阶段计时见 [论文版验证记录](../docs/PAPER_VALIDATION.md)。
候选限制改变、评分公式改变和统计规则改变都可能改变科学结果，不能统称性能优化。

## 8. 曲线标签与执行状态

`SomaprintResult.alignment_quality_verdict()` 使用有效迭代的配对数量曲线：

- 少于两轮有效点：uncertain。
- 每个后继数量至少为前一轮的 90%：correct（允许小幅下降和平台）。
- 否则，末轮数量低于峰值一半：wrong；其他情况 uncertain。

`statistics_ok=False` 的失败占位不进入有效曲线；成功测得的零仍是有效数据。
这是曲线启发式，不是校准过的正确概率，也不保证所有增长曲线都是真匹配。

主 pipeline 还通过 [decision.py](../trufact_alignment/decision.py) 检查执行是否完成：
用户停止/anchor 不足为 stopped；统计或评分失败为 failed；关闭为 off。
只有 done 的曲线标签才能成为默认整体 assessment。即使早期曲线很好，最终统计失败也为 uncertain。
直接使用 SomaPrint 包的客户端也应检查 `aborted_reason`，不能只取曲线标签。

## 9. 测试、来源和进一步阅读

- [tests/](tests/)：模块自测；通过断言让失败真实影响 pytest 退出状态。
- [主测试导航](../tests/README.md)：cutoff/log-space、稀疏等价性、性能重构、失败传播和集成测试。
- [质量诊断实验](../docs/STATUS.md)：H/H0、H/S、固定配对 RANSAC 的测量范围。

MATLAB 对照：`GetDefaultOption.m` → options；`Somaprint_ComputeSomaprint.m`
及 `Somaprint_ComputeSomaprintAnchor.m` → scoring；
`Somaprint_ComputeMatchStatistics.m` → matching/statistics；`Somaprint_Iterative.m` → iterative。
MATLAB 原件和论文不是此 Python 包的运行依赖；不要把开发者机器上的绝对路径当成可移植入口。
需要声称与参考实现等价时，应绑定具体版本和比较样本；上述当前 cutoff 策略以本仓库代码为准。
