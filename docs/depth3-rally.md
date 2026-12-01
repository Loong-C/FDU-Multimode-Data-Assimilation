# 单目整回合误差的下一轮诊断

上一轮脚点模型在 64 个独立回合上的整回合 RMSE 仅由 0.449 降至 0.427 m，未达 20% 精度改善门槛。本轮回到最初的 24 个开发回合（87001–87024），比较求解误差、动力学参数收缩与不同位置的新增空间信息。相同 seed 的多个压力副本始终作为一个统计单位。下文是探索性开发对照。

## 仅改变求解与阻力

下表使用相同的球心、玩家脚点和事件窗口，覆盖全部七种压力。三维和快速中拍沿视线 RMSE 均在共同原始时刻计算，P90 是回合 RMSE 的第 90 百分位，单位为米。

| 估计器 | 整回合 | 快拍沿视线 | P90 |
| --- | ---: | ---: | ---: |
| 原严格连续基线 | 0.5235 | 0.4591 | 0.8376 |
| 上轮脚点、时钟和姿态先验模型 | 0.3946 | 0.3138 | 0.6116 |
| 时钟两维各 3 个节点，每节点重估全部空间参数 | 0.4165 | 0.3033 | 0.6622 |
| 独立 NYCU 数据给出的逐拍阻力离散度 | 0.3928 | 0.3136 | 0.6191 |

**初值。** 对每个压力副本中的两个像素噪声假设，分别比较原初值、只使用地面脚点的初值，以及先固定人工时刻再释放的初值。336 个分支中，同一目标的最大代价改善仅 1.20 × 10⁻⁶。24 个初步压力副本单独重建并比较多初值后的整回合，最大位移 RMS 约 10⁻⁵ m。真实转播片段可以因局部解不同产生大幅跳变，这批模拟球路的误差主要另有来源。[完整分支代价与状态](../results/depth3/rally/clock-development/runs.json)

**时钟与曲率。** 在人工时钟盒内，对于每个独立噪声/段级偏移假设、每个 Gauss–Legendre 节点，单独优化所有空间状态。每个节点内保留空间局部曲率的体积校正，再对节点与两种假设求和。在八个专门复核的开发压力副本上，从每维 3 个增至 5 个节点使结果改变 0.014–0.168 m。两种阶数各自的有效节点数范围为 1.1–8.3，粗网格对窄峰的近似误差可观。5 阶时，在相同输出时刻，“先平均状态参数再积分”与“按节点权重平均各条已积分球路”之间的 pooled RMS 仅 0.008 m。8 组上三种摘要的三维真值 RMSE 分别为 0.500 m（参数均值）、0.504 m（曲线均值）、0.498 m（最接近曲线均值的物理节点解）。只有第一种和第三种严格满足单条飞行动力学。所有这些平均均以节点的条件最优轨迹代替节点内完整空间后验。[阶次与曲线均值复核](../results/depth3/rally/conditional-clock-convergence.json)

**阻力迁移。** 仅从 27 条独立 NYCU 开发球路估计 log k 的 MAD，以 1.4826 换算尺度得到 0.036481。模拟中的先验中心仍沿用已知 DEFAULT_DRAG。其他因素与上轮一致。纯阻力失配时整回合 RMSE 由 0.4424 变为 0.4357 m，联合压力下由 0.4691 变为 0.4657 m。总体收益不足 2 mm，P90 略升。此处只有每拍 ±15% 的阻力扰动，不能把真实 NYCU 的改善幅度直接移植过来。[尺度来源](../configs/depth3/rally-drag.json) · [七种压力结果](../results/depth3/rally/drag-development/summary.json)

## 已确认正常回球提供的信息

下面两种方法均额外获知前两拍是正常回球；最后一拍仍截断。冻结模型在所有 336 个应过网的开发航段，单点估计均已从网柱之间越过网顶。此时既有逐点单侧软惩罚没有改变精度。

另一种处理先以原观测的局部有界时钟后验计算均值和协方差。每一拍构造五个联合不等式，分别表示起止点分居正确半场、穿网平面处两侧网柱余量以及网顶净空。线性化这些几何量，对它们的联合高斯分布用固定的 16,384 个 Sobol 样点截断，将有条件后的均值变化映射回状态，按照各噪声模型的可行概率重新加权。时钟截断分布在此步骤用前两阶矩近似，最后仍从同一组初态与接触时间重新积分。

局部可行概率最小约为 0.668，中位数约为 0.9996。即便点估计已经过网，弱方向上仍有低于网顶的空间解。加入这项事实后，整回合、快拍视线、P90 分别由 0.3946、0.3138、0.6116 m 变为 0.3816、0.2960、0.5910 m，全部 336 个应过网航段仍正确。七种压力的整回合误差均略降。开发回合 87001 的 3 px 放大方向仍能使整条曲线改变约 1.08 m。过网事实适用于确认的正常回球，擦网、未过网、终止未知应另建事件假设。[概率条件化实现](../badminton/depth3_passage.py) · [逐回合概率与净空](../results/depth3/rally/passage-development/runs.json)

## 额外人体图像观测

本实验用相同摄像机投影生成噪声已知的双肩、击球臂肘、腕像素。球员身高在 1.62–1.94 m 内抽样，同一球员的前后两拍共享身高。使用原生成器的地面脚点、起跳和可及偏移，按臂长与拍长生成可达姿势。72 个不同触点里，5 个因原球路几何和抽样身材无法形成可达姿态，1 个缺少关键点，余下 66 个发出观测，其中 6 个远端关节有额外扰动。定位噪声每坐标 3.5 px，另加同帧共用的 1.5 px 平移，并模拟人工时刻与最近视频帧偏差下的腕、肘移动。可选的独立站立身高读数标准差为 0.09 m。以上是模拟检测器的测量模型；实际广播各分辨率下的定位、身份关联与错帧误差还需测量。

估计器只接收脚点、二维关节和可选身高。4096 个确定性姿态样点在肩、肘和腕视线上同时搜索，允许双侧深度分支、肩部倾斜、跳高、臂长、尺度和关节定位误差；最后对腕部范围的后验作分层压缩。主要比较两种拍尖模型，一种直接积分约 0.61 m 的球拍长度壳，另一种保留腕部与未知拍向的前两阶矩（方向各向同性时，球拍的不确定性是约 L²/3 的各向同性方差）。当手臂观测已使用脚点时，移除同触点原脚点残差，避免重复提供脚点精度。

在 24 回合的人工时钟与联合压力两个条件下，所有方法均用相同球心。上轮脚点三维 RMSE 为 0.4165 m，仅加二维腕点并用宽松腕部范围时为 0.4568 m，加入双肩和肘的二阶矩模型为 0.4106 m，再给独立身高读数为 0.4083 m。最后一种的快拍视线误差为 0.3195 m，原模型为 0.3281 m。三者均恢复 3126/3126 个时刻，其中与原严格基线共同 3088 个。显式长度壳更容易出现竞争峰；即使多初值，两个壳模型仍各有一个联合压力回合未能收敛。该组所有方法因此在另外的共同分母上比较，完整出值数单列。[人体实现](../badminton/depth3_body.py) · [逐回合与覆盖率](../results/depth3/rally/landmark-development-paired/summary.json) · [额外身体信息消融](../results/depth3/rally/landmark-moment-development/summary.json)

**方向比特 oracle。** 单独假设能得到腕到拍尖沿观看方向的正负标签，在各向同性球拍方向模型上对相应半球条件化。此标签由真值构造，普通二维姿态模型没有提供。85% 和 100% 正确率的合并三维 RMSE 为 0.401 和 0.402 m；这个小样本中的排序随误差实现和近似模型变化。已知三维脚、肩、肘、腕完全相同的两条反例上，三个触点合并，长度壳模型给两解的对数似然比为 +0.139，加入宽前臂朝向偏好后约为 −0.0004。该对在末拍出手时存在相反的拍尖深度符号，若能独立测准真实符号即可直接排除一解；通常仍需估计腕部本身的深度。[同一身体的两解压力测试](../results/depth3/rally/landmark-signed-oracle/common-body-stress.json)

## 把观测放在末拍接球端

同一组截断球心，额外假设从后续录像确认了接球事件、接球者与一个 ±25 ms 的人工时间窗。原模型仍有三次发射和两处严格连续交接，只增加最后一次飞行的接收边界。所有方法仍在截断的原生时刻评分。接球脚点由不同于训练的噪声抽样独立投影，允许 0.25–1.10 m 的脚到触球水平偏移、起跳和每坐标 3 px 足部定位误差。时间窗内用五节点积分。仅确认时间和接球事实的对照只添加飞行至接球前高于地面的条件。

| 末端证据 | 整回合三维 | 快拍沿视线 | 回合 P90 | 末拍三维 |
| --- | ---: | ---: | ---: | ---: |
| 仅确认接球时间窗 | 0.417 | 0.328 | 0.641 | 0.496 |
| 接球脚点，整回合更新 | 0.381 | 0.352 | 0.560 | 0.412 |
| 接球脚点，在 3 个回合缺失 | 0.382 | 0.352 | 0.560 | 0.415 |
| 接球脚点、双肩肘腕与身高 | 0.389 | 0.358 | 0.564 | 0.427 |
| 20 cm 接球高度 oracle | 0.337 | 0.316 | 0.537 | 0.319 |
| 每坐标 20 cm 的接球三维点 oracle | 0.303 | 0.315 | 0.464 | 0.228 |

每个候选均输出 3126/3126 个时刻，与原严格基线共用 3088 个。首拍、中拍、末拍的三维真值均来自原回合，没有增加评分样本。额外身高与身体观测的接球端有 17 个可用关键点包、1 个带远端关节误差、6 个被遮挡后退回脚点。预设脚点退化模型还包含误关联分支，本批 24 个种子恰未抽到误关联。另对每个接球脚点沿地面视线方向独立添加正或负 0.75 m 的系统偏移。全回合更新的三维 RMSE 变为 0.402 m、中拍沿视线为 0.360 m；仅更新末拍速度时为 0.411 与 0.328 m。[接球测量代码](../badminton/depth3_receiver.py) · [模拟观测与评分](../scripts/depth3_rally_receiver.py)

接球脚点使末拍深度候选变少，也把接球人随机跨步或起跳的误差向前传播。与仅脚点旧模型相比，整回合 RMSE 差值的开发集整 seed bootstrap 95% 区间为 [−0.119, +0.046] m，覆盖零；三维 oracle 的对应区间为 [−0.183, −0.049] m。对 87001 的特定 3 px 弱方向，最大正负重解位移依次为 1.116 m（原模型）、0.622 m（接球脚点）、0.126 m（三维 oracle）。对另两回合，脚点从 0.748/0.652 变为 0.777/0.706 m，三维 oracle 则降至 0.070/0.082 m。一个宽水平可及域的观测价值依赖其与深度弱方向的对齐。首拍的三维测量、图中身体的同侧像素以及较精确的末端测量不能互换。

另一种严格连续更新固定之前的估计时钟、接触点与其他航段，只让末拍出射速度接受新观测。以原图像似然的最后三列 Jacobian 给出条件速度精度，保留原估计速度作先验中心，并重新求解三维速度。零新增信息时原曲线逐时刻复现。接球脚点条件更新使整回合变为 0.411 m、中拍保持 0.328 m、P90 为 0.630 m；三维 oracle 条件更新的整回合为 0.336 m，中拍也保持 0.328 m。双端严格连续可以保护已知航段，但固定空间接缝阻止了末端信息修正前方误差。三个强方向对照中，速度更新后的三维 oracle 仍有 0.928、0.474、0.452 m 位移，远大于同一测量参与整回合调整的结果。[截断反馈对照](../results/depth3/rally/receiver-cut-development/summary.json)

## 同一似然的表示如何改变局部后验

空间观测在不确定接球时刻或人体姿态上积分后，得到标量似然 L。若把 sqrt(−2 log L) 直接作为单个最小二乘残差，无论此观测含两个还是三个度量坐标，该项的 Gauss–Newton 曲率 JᵀJ 最多秩一。对三维 oracle，单标量形式的求解只在 1117/3126 个时刻出值。这一失败仍保留。[标量形式结果](../results/depth3/rally/receiver-development/summary.json)

第二个表示使用单位向量 n 乘相同的标量残差。n 由名义时刻的白化坐标差加一个 0.35 的常数分量再归一化，常数使坐标差为零时也有定义。两种表示的平方和处处相等，展开后的 Jacobian 包含 n 随位置变化的导数。三组开发回合的中心差分检查中，目标平方和最大差约 3 × 10⁻¹⁴，Jacobian 最大分量差约 1.1 × 10⁻⁵。三维 oracle 的出值恢复到 3126/3126。对均值协方差人体模型，使用身高时整回合由 0.4083 降至 0.4027 m、快拍由 0.3195 降至 0.3155 m。其相对旧脚点模型的整 seed 差值区间 [−0.035, +0.009] m 仍覆盖零。这里改善了数值曲率；现有目标导数对似然作的局部近似仍须区别于精确后验。[数值核验](../results/depth3/rally/auxiliary-jacobian.json)

![整回合精度的配对变化，以及三条球路的 3 像素弱方向挑战](../results/depth3/rally/solver-information.png)

## 击球附近实际可见的球心

原受控模拟主动剔除距两个真实内部击球时刻 26 ms 内的观测。本次比较三种采集条件，保持完全相同的真值评分时刻和原有 25 Hz 网格。第一种保留原掩码。第二种仅恢复落在人工给出的击球窗口内的可见中心。第三种直接使用每个可用原生像素，采集规则无需真实击球时刻。三者都保留每五帧的预留、画外缺失与原始连续遮挡，追加的中拍中心在有系统跟踪误差时承受相同偏移。精确时钟对照的零宽窗口没有追加帧。

| 采集条件 | 追加中心数，24 回合 × 7 条件 | 上轮脚点三维 RMSE | 中拍 LOS RMSE | 两个内部时刻 RMSE | 回合 P90 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 原采集 | 0 | 0.3946 m | 0.3138 m | 5.106 ms | 0.6116 m |
| 人工窗内恢复 | 198 | 0.3851 m | 0.3144 m | 4.47 ms | 0.623 m |
| 全部原生可见球心 | 322 | 0.3823 m | 0.3114 m | 4.138 ms | 0.5894 m |

在人工时钟、无额外压力的一层，分别追加 33 和 46 个球心。可见的全部 46 个中心在这一层原本就由脚点模型分到正确的入拍/出拍侧。联合压力下原模型有 8 个归属错误，恢复人工窗内球心后降到 3 个，恢复全部可见球心后降到 2 个。恢复全体中心后，人工干净时钟的 RMSE 由 3.02 降至 2.29 ms，三维 RMSE 由 0.358 降至 0.339 m。按整个 seed 重采样，全部七层的三维差区间为 [−0.029, +0.005] m。偶数 seed 全帧定位噪声一致，这一组的 3D 为 0.493→0.469 m；奇数 seed 的两旁航段有更高精度，为 0.260→0.268 m。模拟测量的逐帧协方差在后一组与实际航段有关。增加数据的同时必须保留跟踪误差，联合压力下原严格基线的速拍 LOS 由 0.584 增至 0.673 m，说明新增错误中心也可强化错误解。[逐组分母与分层](../results/depth3/rally/window-audit/summary.csv) · [归属检查](../results/depth3/rally/window-audit/assignment.json)

有限扰动同样施加在恢复的中心上。24 回合内，每个球心受到 2 px 独立位置抖动时，人工干净、遮挡和联合压力下的整路径 RMS 分别从 0.197/0.204/0.205 m 变为 0.189/0.192/0.192 m。对三个开发样例，将原基线的弱方向在新增时刻按相邻训练帧线性插值，仍满足每点 3 px 的上限。人工窗内恢复后的最大正负变化为 1.104、0.747、0.654 m；恢复所有原生中心后为 0.813、0.747、0.654 m。该比较固定同一扰动形状，没有重新搜索后一采集方案的最坏方向。[有限扰动逐例记录](../results/depth3/rally/native-acquisition-development/perturbations.json)

增加转向附近观测后，还可能出现同一中心来自入拍或出拍的两种归属。另一个数值对照用观测时刻划分人工时钟盒，在每个归属区域内分别求解两种噪声假设，并用该区域内的 Laplace 有界积分重新加权。24 个回合的人工干净和联合压力条件中，恢复人工窗口中心时，旧估计器与分区积分的时钟 RMSE 分别为 5.56 和 4.40 ms，短拍 LOS 为 0.333 和 0.322 m，整回合仅为 0.405 和 0.404 m。这组两法在各自全输出的 3126 个共同时间上评分。原掩码上分区积分几乎不改变结果。入/出拍归属对时间估计有价值，末段的深度弱方向仍然存在。[归属区域积分](../badminton/depth3_clock_cells.py) · [数值结果](../results/depth3/rally/window-cells-development/summary.json)

![三种采集条件下的三维、视线及时间误差](../results/depth3/rally/window-audit/acquisition.png)

## 复现

使用仓库 Python 环境，在根目录运行下列模块。每个输出目录保存原始记录与分母，配置固定开发范围；`paired-development.csv` 中的区间来自按 seed 配对重采样 10,000 次，探索性多重比较未作校正。额外接球观测只能用于确实能见到接球者的视频；高度和三维点 oracle 仍需独立测量。未打开 98001 起的新测试来选择上述模型。[全部配对差与区间](../results/depth3/rally/paired-development.csv) · [源与结果摘要](../results/depth3/rally/manifest.json)

```text
python -m scripts.depth3_rally_develop --methods quadrature3 --out results/depth3/rally/clock-development
python -m scripts.depth3_rally_clock_check
python -m scripts.depth3_rally_develop --methods external_drag --out results/depth3/rally/drag-development
python -m scripts.depth3_rally_develop --methods passage_soft passage_conditional --out results/depth3/rally/passage-development
python -m scripts.depth3_rally_body --scenarios manual_clean combined --output landmark-development-paired
python -m scripts.depth3_rally_body --scenarios manual_clean combined --methods population_wrist population_moment height_moment --output landmark-moment-development
python -m scripts.depth3_rally_body --scenarios manual_clean combined --methods height_moment oracle_sign85_moment oracle_sign100_moment oracle_sign85_last_moment --output landmark-signed-oracle
python -m scripts.depth3_rally_body --scenarios manual_clean combined --methods population_moment_vector height_moment_vector oracle_sign85_vector --output landmark-vector-development
python -m scripts.depth3_rally_receiver --scalar --output receiver-development
python -m scripts.depth3_rally_receiver
python -m scripts.depth3_rally_receiver --methods recipient_foot_pose --output receiver-pose-development
python -m scripts.depth3_rally_receiver --strategy cut --methods clock_only recipient_foot recipient_foot_pose oracle_xyz_20cm --output receiver-cut-development
python -m scripts.depth3_rally_receiver --methods recipient_foot_shifted_75cm --output receiver-shift-development
python -m scripts.depth3_rally_receiver --strategy cut --methods recipient_foot_shifted_75cm --output receiver-cut-shift-development
python -m scripts.depth3_rally_weak
python -m scripts.depth3_rally_auxiliary_audit
python -m scripts.depth3_rally_window
python -m scripts.depth3_rally_window --scope all_visible --output native-acquisition-development
python -m scripts.depth3_rally_window --methods feet_posture_white clock_cells --scenarios manual_clean combined --no-stability --output window-cells-development
python -m scripts.depth3_rally_window_report
python -m scripts.depth3_rally_report
```
