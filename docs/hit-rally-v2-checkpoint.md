# 原生时钟回合检测器检查点

本检查点保存原有未提交的原生帧运动学、多模态输入、RallyHitNet 双模型集成、训练入口、模型及已有验证记录。它们保留在 `codex/robust-hit-detection` 分支，与允许人工事件的单目三维深度研究分开。

- 运动学特征：[hit_kinematics.py](../badminton/hit_kinematics.py)，104 个原始特征。
- 图像补充信号：[hit_multimodal.py](../badminton/hit_multimodal.py)。
- 模型及序列推理：[hit_rally_model.py](../badminton/hit_rally_model.py)。
- 训练入口：`python -m scripts.train_hit_rally`。
- 已有训练/验证记录：[rally_hit_v2.validation.json](../results/hit_detection/rally_hit_v2.validation.json)。记录中的两场验证比赛用于模型和解码策略选择，不能当作新独立测试。

整理时未重新训练或改动算法。四个 Python 文件通过编译；归档模型可在 CPU 加载为两个集成成员，两个不同长度的合成输入均产生有限的五头输出。模型 SHA-256 为 `3736cb819c840d600f1567a38251dca4455eaa83f4d0465baa7513e2cf1e9f1d`，与已有验证记录一致。这些检查确认文件完整和基本推理可运行，不替代完整比赛测试。

生成的三维回放站点目录 `artifacts/depth2-replay-root/` 留在本地并加入忽略规则，避免将可再生成的资源重复提交。

Windows CUDA 训练后端现默认使用 `--gru-training-backend auto`：在 GRU 训练且 dropout 非零时，仅为 GRU 关闭 cuDNN，避免本机已复现的进程收尾异常。卷积、CPU 和推理路径保持原样，权重格式不变。两种历史权重的 CPU/GPU 推理逐位一致，原有异常退出记录仍保留。训练后端变化会影响随机训练结果，应重跑同后端基线后再比较新数据增强。[复现、证据和适用范围](../results/hit_detection/gru-training-backend-audit/README.md)

训练入口新增默认关闭的 `--boundary-positive-views 1`，只从五场 BFMD 训练比赛追加切入后 120 ms 内有完整击球时间范围的样本。实际重算确认旧有 4,408 条序列的输入、标签和顺序逐位不变，追加 448 条后共 4,856 条；107 项回归通过。[采样规则、逐样本审计及复现](../results/hit_detection/boundary-positive-proposal/README.md)

正例增强完整训练已正常退出，独立计分复算和 MP4 入口检查通过。它找回了此前丢失的裁切首拍，但增加窗口误报，15 段训练视频在 ±100 ms 的命中/误报/漏报从 214/2/0 变为 212/3/2，因此不设为默认。冻结福州区间参考下的改进另列，不能当作独立测试或覆盖旧参考。[完整结果和限制](../results/hit_detection/native-boundary-positive-development/README.md)

后续联合训练所需的五场训练比赛姿态字段已补齐，并与两场开发比赛统一为保留原片帧号的肩、肘、腕表示。数据覆盖率、人工回合裁切限制、原始置信分数尺度和全部文件散列均已保存。[数据准备与方法依据](../results/hit_detection/arm-fusion-preparation/README.md)

首个学习式姿态修正实验已完成：只使用同帧肩肘腕与羽毛球几何，并与相同姿态门控、只读原模型分数的网络对照。两场 BFMD 开发比赛的 ±100 ms 命中/误报/漏报从 1276/64/122 小幅改善为 1278/62/120；15 段训练视频仍为 214/2/0，两个误报均未去除。9 项特征/回退测试、300 组匹配计数和目标等价检查通过，完整比赛统计经独立匹配算法复核。新模块保留为实验性接口，未改默认模型或 MP4 CLI。[权重、对照、失败记录及限制](../results/hit_detection/arm-fusion-development-v1/README.md)

加入原帧时钟上的前向手臂运动后，运动几何与同门控的静态几何对照均去掉曼谷误报，15 段训练视频在 ±100 ms 改善为 214/1/0；原九段训练视频为 152/0/0。福州开头误报仍在，不能称总体达到 100%。两场 BFMD 开发比赛分别为 1279/62/119 和 1281/63/117；静态对照的 100 ms F1 略高，因此不能断言运动特征是去除曼谷误报的必要条件。17 项回归及独立匹配复算通过，所有旧标签、原模型分数和独立测试参考保持不变。[完整三组对照与权重](../results/hit_detection/arm-motion-development-v1/README.md)

学习式修正现可通过 MP4 入口的可选 `--arm-model` 使用，必须搭配其绑定的原轨迹模型和 `--mode pose`。130 项回归通过；15 段视频的三种修正及不启用修正共 60 组 API 事件对象与冻结结果完全一致，相同 CPU 线程配置下两组 CLI 完整报告也一致。默认线程数不同产生的微小分数差异另行保留，事件帧未变化。仍未更改默认模型或打开独立测试。[用法、便携权重和验证](../results/hit_detection/arm-motion-video-v1/README.md)

将 390 个训练困难负例统一加权八倍后，三组模型均未去掉福州片头误报，且再次漏掉第 126 帧，15 段训练视频退为 213/1/1，因此保留此前更好的便携模型。补做原 102 个裁切窗口：此前运动几何在增强轨迹 ±100 ms 下为 200/11/13，优于原模型 198/13/15，但 ±50 ms 略退；仍不能将完整训练视频的局部零错推广到裁切或独立比赛。[失败结果、逐样本权重与窗口对照](../results/hit_detection/arm-hard-negative-development-v1/README.md)

进一步追加 544 条随机原视频裁切记录后，137 项回归与数据前缀核验通过，但新模型没有超过此前最佳结果，窗口误报仍在，继续保留原便携模型。[随机裁切增强方案与完整结果](../results/hit_detection/arm-raw-crop-development-v1/README.md)

结构检查确认：固定当前门控、原模型和 ±2 logit 修正幅度时，BFMD 开发比赛至少 45/1398 个参考在 ±100 ms 下不可达，召回率保守上界为 96.7811%。放宽手臂选择仅能为其中 28 个提供姿态证据，需同时改进轨迹时序路径与候选生成；这不是新算法的上界或独立测试成绩。[逐事件证明、限制与覆盖检查](../results/hit_detection/arm-residual-reachability/README.md)

已实现并训练不依赖姿态门控的时序校准及两个对照，新候选覆盖全部开发参考，146 项回归通过；但无界时序模型实际只找回上述 45 个难例中的 2 个，15 段训练视频退为 212/3/2。候选覆盖不能当作召回率，保留此前更好的便携模型，继续研究原始轨迹与姿态的联合证据。[三组对照、窗口检查与难例复核](../results/hit_detection/temporal-calibration-development-v1/README.md)

加入原始轨迹特征及可选姿态分支后，156 项回归通过，BFMD 开发 F1 提高至约 93.56%，但同门控、不读取姿态数值的对照略高，不能把改进归因于姿态。增强轨迹窗口误报从 13 降到 9，完整视频仍有错误，继续保留原便携模型。补充冻结像素区间评分保留了最近距离和最坏距离两种结果，并记录首次适配检查发现的既有参考修正差异；没有修改标签或打开独立测试。[联合模型、对照和区间敏感性](../results/hit_detection/trajectory-fusion-development-v1/README.md)

固定联合模型的事件身份和分数后，学习式校时将 BFMD 开发 ±100 ms 改为 1290/59/108，15 段训练视频改为 214/1/0；168 项回归通过。但 102 个裁切窗口退步，简单整体提前 15 ms 也能解释大部分 100 ms 收益，因此仍保留原便携模型。固定事件数的时间调整上限证明，仅校时不足以消除漏检。未改参考或打开独立测试。[时间定位、常量对照、能力边界和全部核验](../results/hit_detection/timing-refinement-development-v1/README.md)

随后增加按真实击球和明确负例候选组的最大分数损失，三组均未超过起始权重，继续保留原模型。177 项回归通过，完整训练与失败对照已归档。只读姿态覆盖检查发现：113 个开发漏检位置中，有 46 个位置还存在旧球心依赖门控未接纳的可靠手臂观测；这只是后续建模线索，不能计作已找回击球。[候选组训练、被拒绝的权重及姿态覆盖](../results/hit_detection/event-bag-development-v1/README.md)
