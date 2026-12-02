# 单目羽毛球三维轨迹反演病态性根因剖析、画面信息挖掘与工程交接报告

本文档面向后续接手开发的 Agent，系统汇总当前分支 `codex/monocular-depth-identifiability`（涵盖 Stage 1–9A 与 Depth 1–8）在**二维录像恢复三维羽毛球轨迹**核心难题上的数学物理根因、画面潜在视觉线索盘点、既有正负面实验定论、补充原型对比实验结果，以及下一步可直接落地的算法与工程改造方案。

---

## 0. 交接必读：仓库规范与研究红线

在开始任何代码修改或实验前，请严格遵守以下两条仓库准则：

1. **Git 分支与远端同步规范（见 [AGENTS.md](../AGENTS.md)）**
   - 始终在 `codex/` 主题分支上开发；每次 `git commit` 后立即推送至 `origin` 同名分支（合并入 `main` 后亦须推送 `main`）。
   - 交付前必须执行 `git ls-remote --heads origin` 核对本地 `HEAD` 与远端提交哈希一致。
2. **预注册验收与封存数据隔离红线（见 [configs/depth3/acceptance.json](../configs/depth3/acceptance.json)）**
   - **模拟开发集**：仅限种子 `87001–87024`（共 24 个回合，生成器见 [badminton/depth2_cases.py](../badminton/depth2_cases.py)）。
   - **封存校准与测试集（严禁在候选方法与超参数冻结前打开！）**：模拟区间校准种子 `94001–94040`、模拟独立测试种子 `98001–98064`、NYCU 实验室独立右目测试 `022–033`。
   - **允许的输入边界**：在正式单目验收中，`simulated_oracle_information_counts_for_acceptance = false`。允许使用的人工/事件级先验仅限 `hit_count_and_time_windows`、`confirmed_terminal_type_and_time`、`confirmed_ordinary_return`；其余空间约束必须来自自动二维视觉测量或独立标定先验，不得注入任何模拟三维真值。

### 核心代码模块速查

| 模块路径 | 当前职责与局限 |
|---|---|
| [badminton/flight.py](../badminton/flight.py) | 标准三维自由飞行二次阻力动力学 $\dot{\mathbf{v}}=\mathbf{g}-k\|\mathbf{v}\|\mathbf{v}$ 与 RK4 积分 |
| [badminton/camera.py](../badminton/camera.py) · [badminton/video_court.py](../badminton/video_court.py) | 针孔+径向畸变相机模型；广播视频地面白线自动提取与平面度量标定（仅用 $z=0$ 场线交点） |
| [badminton/video_players.py](../badminton/video_players.py) | SSDLite320 球员检测，直接取边界框底边中点反投影至 $z=0$ 作为脚点代理（受起跳视差影响严重） |
| [badminton/rally.py](../badminton/rally.py) · [badminton/reconstruct_rally.py](../badminton/reconstruct_rally.py) | **主干整回合联合求解器**：采用**单打靶法** $(\mathbf{r}_0,\mathbf{v}_0,\dots,\mathbf{v}_{n-1},\boldsymbol{\tau})$，默认未启用硬过网约束 |
| [badminton/depth2_rally.py](../badminton/depth2_rally.py) | 当前模拟开发最优单目候选 `feet_posture_white`（含脚点起跳均值修正、28 点 Gauss–Legendre 有界时钟积分、短拍段级相关像素偏移白化、速度条件化高度宽先验） |
| [badminton/depth2_broadcast_pose.py](../badminton/depth2_broadcast_pose.py) | 广播视频触球前臂/手腕可及域与挥拍线段特征模型 |
| [badminton/depth_broadcast_passage.py](../badminton/depth_broadcast_passage.py) | 在单打靶热启动上用 SLSQP 追回普通回球过网不等式（长回合易耗尽预算、易贴死 3 mm 边界） |
| [badminton/depth2_broadcast_ground.py](../badminton/depth2_broadcast_ground.py) | 将终止窗内残存的 $1\sim 4$ 个 TrackNet 自动点转为软地面碰撞约束（未利用静止球背景差分） |
| [docs/depth2-progress.md](depth2-progress.md) | Depth 1–8 历次迭代、独立审计与失败案例总台账 |

---

## 一、问题根因剖析：为什么几像素偏差会导致严重偏离与“过网变下网”？

单目三维羽毛球重建的剧烈不稳定性，是由**五重物理、几何与数值机制耦合放大**的结果：

### 1. 透视“深度–速度尺度准不变性”与极弱的重力曲率灵敏度（根本物理原因）

固定针孔相机在时刻 $t$ 仅观测单位视线方向 $\mathbf{d}(t)$，空间坐标记为 $\mathbf{r}(t) = \mathbf{C} + \lambda(t)\mathbf{d}(t)$。若忽略重力与空气阻力，将深度与初速度按同一比例缩放 $\lambda(t)\to\alpha\lambda(t),\,\mathbf{v}_0\to\alpha\mathbf{v}_0$，所有帧的二维重投影误差恒为 **0 px**。

在纯二维点轨迹中，绝对深度尺度 $\lambda$ 完全依赖已知米制重力加速度 $g = 9.81\text{ m/s}^2$ 在图像上产生的竖直下垂曲率。在俯角为 $\theta$、焦距为 $f$、视距为 $D$ 的机位下，固定时长 $T$ 的飞行段首尾视线后，弧线中点像素下垂量对深度 $D$ 的导数仅为：

$$
\left|\frac{\partial \Delta v_{\max}}{\partial D}\right| \approx \frac{f g \cos\theta \, T^2}{8 D^2}
$$

代入福州标准转播机位参数（[results/stage3/camera.json](../results/stage3/camera.json)：$f = 3048.16\text{ px}$，$D \approx 35\text{ m}$，$\theta \approx 16^\circ$）：
- 对 $T = 0.36\text{ s}$（25 fps 下约 9 帧）的平抽/杀球，**三维深度每偏离 $1\text{ m}$，图像中点仅变化 $0.37\text{ px}$**；对 $T = 0.12\text{ s}$（4 帧短窗）更是仅有 **$0.042\text{ px/m}$**（深度差 $2\text{ m}$ 仅对应 $0.088\text{ px}$，见 [depth-identifiability.md](depth-identifiability.md)）。
- **逆向放大效应**：只要二维检测器在每段弧线中部产生 $+2\sim 3\text{ px}$ 上拱、两端产生 $-2\sim 3\text{ px}$ 下压的慢变曲率偏差（见 [depth4-pixel-audit.md](depth4-pixel-audit.md) 的最不利扰动形态），求解器就会将其解释为“像素重力加速度变小”，从而将**整条多拍连续轨迹整体沿相机视线向远端推开 $2.8\sim 4.3\text{ m}$**。在 `87001` 的有限像素审计中，`feet_posture_white` 的 $2.7759\text{ m}$ 整路 RMS 变化里有 $2.7755\text{ m}$（**99.97%**）纯粹发生在相机视线径向，垂直视线方向仅变化 $0.048\text{ m}$。

### 2. 顺向低俯角机位的“过网高度放大定律”（为什么原本过网的球恢复后会下网？）

转播相机位于近端底线后上方 $(C_x, 0, C_z)$（如 $C_x \approx -33.1\text{ m} < 0,\, C_z \approx 10.2\text{ m}$），沿球场长轴顺向俯视，过网顶处视线俯角正切为 $\tan\theta_{\text{ray}} = \frac{C_z - z^*}{-C_x} \approx 0.26$。

设真实羽毛球在时刻 $t^*$ 越过网面 $(0, y^*, z^*)$。若重建轨迹在 $t^*$ 时刻仍穿过同一图像像素，但存在沿视线向远端的正向深度偏差 $\Delta x > 0$，则此时重建点位于 $x_{\text{rec}}(t^*) = +\Delta x$、高度 $z_{\text{rec}}(t^*) = z^* - \tan\theta_{\text{ray}}\Delta x$。该轨迹真正穿过球网平面 $x = 0$ 的时刻变为 $t_{\text{net}} \approx t^* - \Delta x / v_x$，在网面 $x = 0$ 处的重建高度相对真实过网高度的变化量为：

$$
\Delta z\big|_{x=0} \approx -\left(\tan\theta_{\text{ray}} + \frac{v_z}{v_x}\right)\Delta x
$$

考察羽毛球实战中最普遍的两类贴网球路：
1. **远端向近端下压球（杀球、吊球、扑球）**：$v_x < 0$ 且过网时下降 $v_z < 0 \implies v_z / v_x > 0$；
2. **近端向远端上升球（平抽、挑球、推扑上升段）**：$v_x > 0$ 且过网时上升 $v_z > 0 \implies v_z / v_x > 0$。

**在这两类主力球路中，$\tan\theta_{\text{ray}}$ 与 $v_z/v_x$ 严格同号相加，放大系数高达 $-0.5 \sim -1.1\text{ m/m}$！** 一记原本高于网顶 $10\sim 15\text{ cm}$ 的贴网好球，只要深度被高估 **$15\sim 30\text{ cm}$**（对应弧线曲率不到 $0.2\text{ px}$ 的变化），其在 $x=0$ 处的高度就会直接跌破 $1.524\text{ m}$ 网顶，造成“视频画面中明明过网、三维恢复后却穿网不过”的典型失真。

### 3. 强二次阻力的径向双分支分岔与参数共线补偿

羽毛球阻力系数极大（标准球 $k \approx 0.217\text{ m}^{-1}$，在广播视距 $\lambda \approx 30\text{ m}$ 下恒满足 $k > 2/\lambda$）。向垂直视线平面投影角加速度：

$$
\mathbf{P}_d\ddot{\mathbf{d}} = \frac{\mathbf{P}_d\mathbf{g}}{\lambda} - \left[k\sqrt{w^2 + b^2} + \frac{2w}{\lambda}\right]\dot{\mathbf{d}}
$$

括号内关于径向速度 $w = \dot{\lambda}$ 的函数非单调：即使三维起点与切向角速度完全已知，仍存在一正一负两个径向初速（例如 $+18.41\text{ m/s}$ 与 $-36.13\text{ m/s}$）给出完全相同的瞬时角减速度（[depth-identifiability.md](depth-identifiability.md)）。同时，若在缺乏尺度锚点的单拍上自由估计 $k$，$\delta\log k$ 会与深度和初速强补偿，极小像素噪声即可令 $k$ 坍塌或反向飙升。

### 4. 自治流时钟对称性与“单打靶法（Single Shooting）”链式数值病态

- **时间—深度耦合**：自由飞行 ODE 时间自治，将发射时刻平移 $\delta\tau$ 并把初态替换为流映射 $F_{\delta\tau}(\boldsymbol{\theta})$，内部自由飞行帧的二维投影完全不变。在多拍耦合下，$30\text{ ms}$（不足 1 帧）的触球时钟偏移在高速球上即可在同一视频帧产生 $>1.2\text{ m}$ 的径向位移（[depth2-broadcast.md](depth2-broadcast.md)）。
- **单打靶链式病态**：[badminton/rally.py](../badminton/rally.py#L269-L311) 当前以首拍位置 $\mathbf{r}_0$ 和各拍初速 $(\mathbf{v}_0, \dots, \mathbf{v}_{n-1})$ 为未知量顺序积分整回合：$\mathbf{r}_{j+1} = \mathbf{r}_j + \Delta\mathbf{s}_j(\mathbf{v}_j, \Delta\tau_j)$。前序拍初速或时钟的微小扰动会刚性平移后续全部 $10\sim 22$ 拍，形成稠密下三角块雅可比矩阵——不仅令硬过网 SLSQP 在长回合中极易耗尽迭代预算，还导致输入像素仅挪动 $1\sim 2\text{ px}$ 时优化器跳入另一局部极小值分支（如福州 `3_07_05` 冷启动跳变 `3.58 m`）。

### 5. 截断开端无锚点 + 边界框底边直投地面的起跳视差漏洞

在 [badminton/video_players.py](../badminton/video_players.py#L47-L75) 中，算法将人体检测框底边中点直接反投影至 $z = 0$。当远端球员起跳杀球（脚离地 $h = 0.35\text{ m}$）时，沿 $16^\circ$ 视线投向 $z=0$ 会把脚点水平坐标凭空向后场推远 $\Delta x = h\frac{x - C_x}{C_z} \approx \mathbf{1.28\text{ m}}$；叠加各向同性的 $\pm 1.5\text{ m}$ 臂展球拍容许域，单次触球的合法深度范围宽达 **$>4\text{ m}$**。若末拍又在落地前被截断而无终端锚点，即使同时满足硬连续、硬地面、硬过网与硬人体可及域，仍能容纳两条逐帧像素差 $<2.79\text{ px}$ 却相距 **$3.861\text{ m}$** 的合规轨迹（[depth5-feasible-pairs.md](depth5-feasible-pairs.md)，给出无额外信息时任意点估计器的最坏 RMSE 理论下界 $\ge 1.931\text{ m}$）。

---

## 二、比赛画面中可利用的其他信息盘点（按深度约束杠杆率排序）

要实质性压缩视线方向的自由度，必须挖掘**锚定于已知三维平面（$z=0$ 地面、$x=0$ 球网）**或**消除系统性定位偏置**的画面信息：

| 优先级 | 画面/多模态线索 | 物理作用机制与深度杠杆率 | 提取可行性与注意事项 |
|---|---|---|---|
| **P0** | **死球落地弹跳折点与静止球前景（$z = 0.025\text{ m}$）** | 球头触地及静止时严格位于 $z = 0.025\text{ m}$ 已知平面，在福州/曼谷机位下 **$1\text{ px}$ 仅对应 $2.5\sim 5.2\text{ cm}$ 地面深度误差**，直接锁死末拍三维终点并向前传导 | TrackNet 依赖帧差运动，球落地减速/静止后即漏检（`Visibility=0`）；但用**时域中值背景差分 + 末段轨迹外推扇区门控 + 白场线掩模**可稳定检出持续 $10\sim 40$ 帧的白色静止球 |
| **P0** | **回合过网拓扑事实 + 球网平面（$x=0$）视觉交互** | 凡对手合法接回的一拍必穿过 $x=0$ 且 $z > \text{net\_height}(y)+r_{\text{cork}}$；触网死球直接锁在 $x=0$；擦网滚网球在顶白网带处产生显著局部帧差涟漪，可将过网点三维锁至厘米级 | 顶白网带宽 $7.5\text{ cm}$ 且不透明，球与网带重叠时：近端球（$x<0$）遮挡网带，远端球（$x>0$）被白网带遮挡。另可把白网带亚像素脊线并入相机标定复核非共面俯仰角（注：福州自动标定与手标网柱在网顶处竖直差仅 `0.02 px`，主误差不在网高标定） |
| **P0** | **场馆顶光下的球员足底地胶保色度阴影** | 正式比赛顶光近竖直向下。球员起跳 $30\text{ cm}$ 时，身体像素尺度仅变 $0.5\text{ px}$（不可测），但**鞋底与地胶本色暗影的竖直间距达 $22\sim 35\text{ px}$**！反投影地胶阴影中心可直接消除 $1\sim 3\text{ m}$ 的起跳深度偏置；腾空时长 $\Delta t_{\text{air}}$ 还可由 $h_{\max}=\frac{1}{8}g\Delta t_{\text{air}}^2$ 物理定界跳高 | 在绿色/蓝色地胶上，阴影满足“相对时域中值背景色相变化 $|\Delta H| < 14^\circ$、明度下降 $\Delta V \in [-95, -13]$”。注意远端球员上半身位于深色广告牌背景前，需基于人体框向下搜索地胶区暗影，避免小腿在深色背景处断连 |
| **P1** | **时域背景差分去白线/白网带混叠 + 曝光拖影方向** | 羽球飞越白网带或白色场线时，原始热力图/连通域质心会被白线拉偏 $2\sim 5\text{ px}$（正是诱发曲率病态的罪魁祸首）；先减中值背景再提条纹中心可将定位偏置压回 $\le 1.2\text{ px}$ | 单帧运动模糊拖影长度 $\tau_{\text{exp}}\|\dot{\mathbf{u}}\|$ 仍属角速度量，不直接破除尺度不变性，但其切线方向可在触拍折返附近辅助区分入拍/出拍帧归属 |
| **P1** | **有向生物力学击球链 + 同侧球员跨拍移速上界** | 杀球/高远球触点必位于躯干朝球网一侧的前上方而非背后 $1.5\text{ m}$，可消除“同手腕下拍杆前倾 vs 后倾 $\pm 0.54\text{ m}$”符号歧义（[depth2-rally.md](depth2-rally.md)）；同一球员在 $j\to j+2$ 拍间的水平平均移速受人体极速（$\le 5.2\text{ m/s}$）约束 | 对极端被动反手救球保留重尾/混合背景分量（如 6% 离群容忍），防止硬裁切真实极限救球（`87022` 案例） |
| **P2** | **低空羽球地胶阴影 / 广播音频间隔 / 稀疏第二视角** | 距地 $<1\text{ m}$ 网前/救球时可见球影与球构成单帧双射线三角化；广播音频可辅助粗筛大时窗竞争解；侧向第二视角仅补 $2\sim 3$ 帧即可正交截断视线零空间 | 多灯馆高空球影弥散不可见；普通转播音频混音与延迟未知，无法充当毫米/毫秒级空间传感器（[depth6-audio.md](depth6-audio.md)） |

---

## 三、已有工作梳理：避免重复踩坑的负面与正面定论

### 1. 外部相关研究对照
- **MonoTrack**（CVPRW 2022，[docs/sources/monotrack.md](sources/monotrack.md)）：采用场线标定 + HitNet 击球分段 + 姿态辅助 + 逐拍自由拟合阻力 $C_d$。本仓库实验已证实：**逐拍独立求解且单拍自由放开阻力 $k$** 在短窗与微弱像素噪声下会导致拍间米级断裂及 $k$ 反向发散，必须改为**整回合连续耦合 + 同场/同回合受限共享阻力**。
- **阴影几何与规范平面方法**（CVPRW 球影重建、CVPR *Where Is The Ball*）：验证了“将单目悬空点锚定到已知参考平面（地面交点、投射阴影）”是单目体育重建中最稳健的几何破局手段。

### 2. 本分支 Depth 1–8 已锁定的关键结论（切勿重复试错）
- **已验证有效**：
  1. **恒定二次阻力 ODE 物理精度充足**：在 NYCU Vicon 真实羽毛球三维数据上，恒定 $k$ 自由飞行物理下界已达 **1.3–1.5 cm**（[exp-improvement-probes.md](exp-improvement-probes.md)），**无需引入复杂变阻力幂律或弱约束随机过程噪声**。
  2. **跨批次阻力分布收缩显著有效**：在 18 条球场双机位独立测试上，用独立训练分布约束逐拍 $\log k$ 将单目三维 RMSE 从 `0.309 m` 降至 **`0.187 m`**（右图从 `25.65 px` 降至 `12.83 px`，[depth2-nycu.md](depth2-nycu.md)）。
  3. **触拍边界帧隔离 ROI 极高**：仅排除触拍瞬间模糊混叠的 `t=0` 边界帧并配合 soft-L1，福州单拍测试集留出误差即从 `4.54 px` 降至 `2.49 px`（[exp-improvement-probes.md](exp-improvement-probes.md)）。
  4. **稀疏辅视角上限极高**：在三个困难开发回合上，仅补充第二机位 **3 帧**（含 `1 px` 噪声与 `5 ms` 同步误差并联合估计共同偏移），三维 RMSE 即从 `0.528 m` 骤降至 **`0.051 m`**（[depth7-sparse-view.md](depth7-sparse-view.md)）。
- **已严格证伪（请勿再次投入）**：
  1. **仅靠更精确的非线性后验采样消除跳变**：三拍 14 维完整重要性采样（最高 65,536 点，ESS 达标）在 3 px 强方向下仍偏移 `2.777 m`（[depth7-posterior.md](depth7-posterior.md)）。
  2. **仅靠图像低频相关噪声先验强压敏感度**：虽能减小扰动移动，但会把正常开发回合的三维真值误差从 `0.416 m` 推高至 `0.516 m`（[depth2-progress.md](depth2-progress.md)）。
  3. **靠人体像素尺寸（肩宽/躯干长）或前后低运动踝点反推跳高**：三种身体尺度估计跨度中位数达 `1.90 m`，且知道精确二元着地标签或模拟前后脚支撑后，强 3 px 扰动仍达 `2.53 m`（[depth5-foot-contact.md](depth5-foot-contact.md)、[depth7-ground-support.md](depth7-ground-support.md)）。
  4. **仅最小化局部预测方差来保护有界像素最坏偏移**：方差最小化可能反而放大特定方向的 3 px 有限位移，或将薄弱点从回合中部推向起点（[depth8-view-design.md](depth8-view-design.md)）。

---

## 四、交接前完成的补充原型实验与定量证据

为验证上述改进方案的实际投入产出比，我们在开发集与真实转播视频上完成了三组无污染原型实验（所有轨迹均经仓库原版 `flight_states` 精确复核，接缝 $< 10^{-10}\text{ m}$）：

### 实验 1：真实转播 MP4 的地面静止球与球员地胶阴影提取
- **地面静止球提取**：在福州 `3_18_17`、曼谷 `1_02_00`、`1_03_02` 等原片的死球尾段（此时 TrackNet / 发布方 CSV 标注已全部为 `Visibility=0`），利用 25 帧时域中值背景差分提取出持续静止 $10\sim 38$ 帧的羽球亮斑，帧间质心抖动仅 `0.08–0.99 px`，在 $z=0.025\text{ m}$ 平面上的深度灵敏度为 **`2.5–5.2 cm/px`**。
  - *工程避坑*：不可盲搜整幅球场（场线边缘微抖动会产生伪常亮像素，且拾球球员走近时大核膨胀会遮蔽真球），必须**限定在末拍最后可见球心的外推扇区内并剔除静态白场线脊线掩模**。
- **地胶保色度阴影去起跳视差**：在福州 `3_18_17` 第 413 帧（桃田贤斗远端起跳杀球），传统边界框底边直投 $z=0$ 将其错误定在 $x = +11.66\text{ m}$，而绿色地胶保色度暗影直接将其拉回底线附近（消除 **$3.94\text{ m}$** 深度偏置）；同片第 427 帧（周天成近端贴地跨步救球）鞋底与地胶阴影间距为 `0.0 px`，水平位置差仅 `0.069 m`。

### 实验 2：24 回合（`87001–87024`）多打靶 BVP 消融 + **重新搜索各方法自身最不利 3 px 圆盘扰动审计**
严格遵循 [depth4-pixel-audit.md](depth4-pixel-audit.md) 协议：对每个候选方法分别做完整冷启动中心差分求数值雅可比 $D = \partial X / \partial u$，在“每一帧球心位移模长 $\le r$”约束下用块幂迭代重新搜索**该模型自身最脆弱的扰动方向**并冷启动重解。辅助输入仅使用带 `3.5 px` 噪声的二维地胶阴影像素与带 `2.5 px` 噪声、`±20 ms` 误差的末拍地面弹跳二维像素（绝未使用任何三维真值）：

| 模型配置 | `manual_clean` 整路 RMSE / P90 (m) | `combined` 联合压力 RMSE / P90 (m) | `87001` 自身最坏 3px RMS (局部增益) | `87012` 自身最坏 3px RMS (局部增益) | `87018` 自身最坏 3px RMS (局部增益) |
|---|---:|---:|---:|---:|---:|
| `Baseline0`（单打靶 [rally.py](../badminton/rally.py)） | 0.4552 / 0.7353 | 0.5805 / 1.0228 | 4.295 m (`1.313 m/px`) | 2.712 m (`0.902 m/px`) | 2.651 m (`0.898 m/px`) |
| `Baseline1`（`feet_posture_white`） | 0.3578 / 0.5479 | 0.4662 / 0.7035 | 2.776 m (`0.939 m/px`) | 1.632 m (`0.556 m/px`) | 1.472 m (`0.512 m/px`) |
| `M1_BVP_Net`（接触点多打靶 + 过网屏障，无额外输入） | 0.4086 / 0.6356 | 0.5454 / 0.8356 | 3.024 m (`1.073 m/px`) | 2.022 m (`0.677 m/px`) | 1.921 m (`0.634 m/px`) |
| `M2_Shadow_BVP`（`M1` + 二维地胶阴影像素） | 0.4179 / 0.6809 | 0.5545 / 0.8630 | 2.589 m (`0.863 m/px`) | 1.439 m (`0.474 m/px`) | 1.310 m (`0.431 m/px`) |
| **`M3_Shadow_TerminalUV`（`M2` + 末拍地面弹跳二维像素）** | **0.2526 / 0.3514** | **0.3756 / 0.4764** | **1.193 m (`0.412 m/px`)** | **0.791 m (`0.268 m/px`)** | **0.645 m (`0.221 m/px`)** |
| **`M3` + 背景差分去白线混叠（偏置上限压至 $1.2\text{ px}$）** | **0.2526 / 0.3514** | **0.3756 / 0.4764** | **0.492 m** | **0.322 m** | **0.264 m** |

> [!NOTE]
> 上表中 `M1–M3` 尚未合入 `Baseline1`（[badminton/depth2_rally.py](../badminton/depth2_rally.py)）已有的 **28 点 Gauss–Legendre 有界时钟积分**与**短拍段级相关偏移双分支白化**（这两项正是 `Baseline1` 在无终端条件下优于纯 MAP `M1` 的原因）。下一阶段将“多打靶 BVP 参数化”与“有界时钟积分 + 短拍相关白化”直接融合，可同时兼得两者的全部收益。

### 实验 3：福州与曼谷 4 个真实完整转播回合（共 54 拍、50 次应过网回球）验证
使用**块带状稀疏多打靶 BVP 求解器**（结合 `jac_sparsity`、前臂可及域、半场交替符号、过网光滑屏障、同球员跨拍移速上界及地面终点二维锚），在完全相同的留出帧划分（`frame % 4 == 2` 严格留出）与 8 组 $\pm 3\text{ px}$ 全局/短拍冷启动重解下对比：

| 真实比赛回合（拍数） | 留出人工像素 RMSE：脚点 / 前臂 / **多打靶 BVP** | 正常回球过网：脚点 / 前臂 / **多打靶 BVP**（最低净空） | **多打靶 BVP** 3px 最坏 3D RMS / P90 (m) |
|---|---:|---:|---:|
| `fuzhou_3_02_00`（14 拍） | 3.544 / 3.566 / **3.595 px** | 11/13 · 12/13 · **13/13**（`4.09 cm`） | **0.0569 / 0.1259 m** |
| `fuzhou_3_07_05`（6 拍） | 5.866 / 5.886 / 6.495 px | 5/5 · 5/5 · **5/5**（`1.22 cm`） | **0.1718 / 0.2210 m**（消除原单打靶 `2.38 m` P90 跳变） |
| `bangkok_1_02_00`（22 拍） | 8.812 / 8.685 / **8.699 px** | 19/21 · 21/21 · **21/21**（`15.01 cm`） | **0.0546 / 0.0484 m**（较原前臂 `0.304 m` P90 提升 **6 倍**） |
| `bangkok_1_03_02`（12 拍） | 9.457 / 9.586 / 9.687 px | 5/11 · 11/11 · **11/11**（`13.83 cm`） | **0.1770 / 0.2895 m** |

---

## 五、给下一位 Agent 的具体工程落地路线图

建议按 **P0（求解内核升级）→ P1（真实视频视觉锚提取）→ P2（置信集合与稀疏辅视角接入）→ P3（独立验收封存）** 顺序推进：

### 阶段 P0：构建“多打靶边值（Multiple-Shooting BVP）+ 有界时钟/相关噪声混合”统一求解器
1. **新建模块建议**：`badminton/bvp_rally.py`（保持与 `fit_rally` / `fit_depth2_rally` 兼容的返回结构 `RallyFit`，不破坏历史复现脚本）。
2. **核心数学与工程实现要点**：
   - **决策变量**：以接触点位置 $(\mathbf{r}_0, \dots, \mathbf{r}_{n-1})$ 及终端节点 $\mathbf{r}_n$（落地终止时固定 $z_n = 0.025\text{ m}$ 仅优化 $(x_n, y_n)$；触网终止时固定 $x_n = 0\text{ m}$ 仅优化 $(y_n, z_n)$；空中截断时优化 $\mathbf{r}_n \in \mathbb{R}^3$）加可变时钟偏移 $\delta\boldsymbol{\tau}$ 为状态变量。
   - **批量向量化积分与三次 Hermite 插值**：不要在残差内部对每拍单独调用 Python 循环的 `flight_states`。应将全部 $n$ 拍（连同 $3n$ 个初速扰动列，共 $4n$ 条轨迹）组装为 `(4*n, 6)` 张量，在归一化网格 $s\in[0,1]$ 上执行 48–64 步纯 NumPy 批量 RK4 一步解出全部边值初速 $\mathbf{v}_j$，再用三次 Hermite 插值评估任意观测帧；收敛后用原版 `flight_states` 做 3 步 Newton 精修，确保接缝误差 $<10^{-10}\text{ m}$。
   - **块带状稀疏雅可比（`jac_sparsity`）**：第 $j$ 拍内的像素残差仅依赖 $(\mathbf{r}_j, \mathbf{r}_{j+1}, \tau_j, \tau_{j+1})$，在 `scipy.optimize.least_squares` 中传入精确的带状稀疏掩模，使 20 拍以上长回合的雅可比差分列数从 $O(n)$ 降为常数（约 12 次组评估）。
   - **融合 `depth2_rally.py` 统计层**：在多打靶 BVP 最优解处保留 [badminton/depth2_rally.py](../badminton/depth2_rally.py#L26-L89) 的短拍段级相关偏移白化（`bias_scale=4.0`）与有界时钟 Gauss–Legendre 积分，兼顾无终端截断场景（即原 `create_case` 接口）的精度。
   - **Windows 多进程性能注意**：调用 `ProcessPoolExecutor` 时务必配合 `threadpoolctl.threadpool_limits(limits=1)` 或设置 `OMP_NUM_THREADS=1`，否则 OpenBLAS 线程争用会导致 10 倍以上减速。

### 阶段 P1：升级真实视频前端的三大视觉提取器
1. **轨迹引导的中值背景差分落地/静止球检测器**（扩展 [badminton/depth2_broadcast_ground.py](../badminton/depth2_broadcast_ground.py)）：
   - 对 `terminal.kind == "ground"` 的录像，复用标定阶段已计算的时域中值图 $B_{\text{med}}$，在末拍最后可见球心的外推扇区内搜索 `I_gray - B_med_gray > 25` 且排除静态白场线脊线与球员掩模的小连通域；
   - 同时提取首次触地运动折点与死球持续静止簇中心 $(u_{\text{rest}}, v_{\text{rest}})$，构造 $z = 0.025\text{ m}$ 地面锚点残差。
2. **球员地胶保色度阴影接地与有向可及域**（扩展 [badminton/video_players.py](../badminton/video_players.py) 与 [badminton/depth2_broadcast_pose.py](../badminton/depth2_broadcast_pose.py)）：
   - 在球员检测框足部下方地胶区域检测 $|\Delta H| < 14^\circ$ 且 $\Delta V \in [-95, -13]$ 的本色暗影，输出无起跳视差的地面坐标 `shadow_xy_m` 及由鞋底—阴影间距估算的离地高度区间；
   - 将触球点先验中心沿朝网方向前移 $0.10\sim 0.25\text{ m}$，并结合出射仰角区分头顶高点与下手低点。
3. **跨白线/白网带帧的背景差分亚像素重定心**：
   - 在 [scripts/depth2_broadcast_rgb.py](../scripts/depth2_broadcast_rgb.py) 基础上，对距离静态白色场线或白网带 $< 10\text{ px}$ 的球心检测框强制扣除时域中值背景后再计算条纹质心，消除 `2–5 px` 白线吸附偏置，并将触拍前后 $\pm 1$ 帧设为低权重保护帧。
4. **阻力系数策略固化**：
   - 严禁在单拍无三维尺度锚点时自由放开 $k$；对完整回合采用同回合/同场共享对数阻力强先验收缩（先验尺度参考 NYCU 独立标定的 $\sigma_{\log k} \approx 0.036$，见 [configs/depth3/rally-drag.json](../configs/depth3/rally-drag.json)）。

### 阶段 P2：单目残余歧义的诚实表达与回放集成
- 对既无落点又无下一拍接球、且高远球长时间出画的极端截断片段，不要强行输出虚假的窄误差条：应接入 [badminton/depth8_bounded_design.py](../badminton/depth8_bounded_design.py) 与 [docs/depth8-bounded-set.md](depth8-bounded-set.md) 的**有界像素偏差置信集合** $Q_\epsilon(\theta) \le \chi^2_{2N}(0.95)$，在 Shuttle Replay Lab（[badminton/replay.py](../badminton/replay.py)）中对竞争解包络超标的航段自动显示歧义带。
- 若面向自采训练分析场景，可按 [docs/depth7-sparse-view.md](depth7-sparse-view.md) 提供稀疏双机位融合入口（侧向手机仅需每回合提供 2–3 帧关键球心并联合拟合共同同步偏移 $\delta$，即可达到 $\sim 5\text{ cm}$ 精度）。

### 阶段 P3：严格按预注册协议完成验证
1. 先仅在模拟开发集 `87001–87024`、福州开发集（`3_02_00`, `3_07_05`）和 NYCU 开发集上完成消融，并必须运行**新模型自身重新搜索的最不利 1/2/3 px 逐帧圆盘扰动审计**（参考 [scripts/depth4_pixel_audit.py](../scripts/depth4_pixel_audit.py)）。
2. 确认开发集同时满足精度改善、99% 以上覆盖率、$<10\text{ \mu m}$ 接缝、普通回球 100% 过网及有限像素扰动门槛后，先封存代码与配置哈希，再一次性打开 `94001–94040` 校准区间乘数并在 `98001–98064` 与新比赛回合上执行盲测（见 [configs/depth3/acceptance.json](../configs/depth3/acceptance.json)）。
