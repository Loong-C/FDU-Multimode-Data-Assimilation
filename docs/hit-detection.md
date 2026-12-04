# 从比赛原片检测击球

2026-12-03 的持续开发以全部可评分击球零误报、零漏报为目标，按 ±100 ms 计事件匹配，同时报告 ±50 ms 时刻精度。当前尚未达到目标。RallyHitNet 已完成封存后的首轮新片及整场轨迹测试，结果见下文；后半部分历史全英和原片测试表对应 ContactTCN。

本轮整场审计发现，人工回合裁切会影响模型的首拍预测。相同 v2 权重在两场 BFMD 验证比赛上，裁切推理首拍命中 94/140，完整时间轴推理为 78/140，且在人工回合窗外检出 23 次。仅在回合前补 15 帧无球观测即可复现大部分退化。训练现已支持 `--context-padding`，并修正变长批次的归一化统计，以免补齐区域改变真实帧的特征。运动学窗口也改用稳定的相对时钟，源视频时间戳继续用于输出。

上下文模型已训练并归档为 `results/hit_detection/rally_hit_context.npz`，SHA-256 为 `9b1b92492d32b55a6106a4121eeccf4ba38b5a31c2791e9aff8f3926172500e0`。在修复后的同一套推理代码上，按两场验证比赛的完整原时钟推理，以所有已知击球和全部预测作全局匹配，±100 ms F1 从 91.03% 提高到 92.97%，±50 ms 从 86.19% 提高到 87.84%。回合内首拍命中由 78/140 提高到 95/140，窗外检出由 23 降到 5。新模型全局 ±100 ms 为 1269 命中、63 多报、129 漏报，仍有改进空间。上述指标来自开发验证集。[完整时钟对照](../results/hit_detection/context-full-clock-comparison.json)

相同源视频及观测缓存的九段原片开发对照共包含 151 个参考击球。旧 v2 权重结合热图恢复，在 ±100 ms 下为 147 命中、3 多报、4 漏报，在 ±50 ms 下为 128 命中、22 多报、23 漏报。加入球员融合后，±100 ms 为 147/4/4。上下文新权重在完整多模态下为 145/6/6，原片适应能力仍需改进。福州三段均无音轨。放宽弱热图恢复及局部折线重定位的开发实验未提高总命中数。[旧实现对照](../results/hit_detection/multimodal-archived-development.json) · [修复后原权重](../results/hit_detection/multimodal-development.json) · [上下文权重](../results/hit_detection/multimodal-context-development.json)

第二轮以这九段原片作为训练样本，结合五场 BFMD 训练比赛进行低学习率微调，归档权重为 `rally_hit_raw.npz`。两场 BFMD 验证比赛决定检查点和阈值。完整时间轴上的全局 ±100 ms 为 1275 命中、64 多报、123 漏报，F1 为 93.17%，回合内首拍命中 100/140。九段训练原片按原参考及增强球心模式评分为 147/3/4，±50 ms 为 131/19/20。[训练来源和选择记录](../results/hit_detection/rally_hit_raw.validation.json) · [整场验证](../results/hit_detection/raw-adaptation-full-clock.json)

错误驱动的逐帧审阅确认 `match1_1_01_00` 的 568 附近有一拍漏标，并为 `3_18_17` 的 450、506 提供了偏后的触拍区间。主代理和图像审阅代理都检查了原始像素，在单独的开发参考修订文件中采用 568、453、508 作为代表帧，分别记录支持区间 567–570、452–454、507–509。此修订属于看过错误后的开发数据审定。按修订参考补充评分，原 v2 与微调模型在增强球心模式下均为 150 命中、0 多报、2 漏报，微调模型 ±50 ms 为 134/16/18。剩余两次漏拍分别位于 `3_18_17` 的 526 和 `fuzhou_3_02_00` 的 223，均有真实挥拍画面及连续球心缺失。[像素证据及取景坐标](../results/hit_detection/development-raw-reference-proposal.json) · [修订记录](../configs/hit-events/development-reference-corrections.json) · [微调模型补充训练评分](../results/hit_detection/raw-adaptation-reviewed-training.json)

已下载开发比赛的自动球员框和部分姿态元数据。审计发现发布文件的可用性紧贴人工回合窗，直接使用可用性会引入边界信息。两场验证比赛的整场视频公开下载遇到登录验证，完整原片姿态验证仍待取得视频。球员框几何侧别实验仅用于开发诊断。[元数据来源、散列与可用性审计](../results/hit_detection/bfmd-visual-source-audit.json)

发球前候选窗已从固定 0.5 s 改为可随权重保存的参数。使用 1.0 s 候选窗重训后，两场验证的 1398 个击球都落入候选范围。完整时间轴 F1 为 93.58%（±100 ms）与 87.45%（±50 ms），回合内首拍为 102/140。候选覆盖不等于实际检出，两个长遮挡发球的首个可见球心已晚于第二拍，需要额外视觉证据恢复触拍时刻。[候选覆盖](../results/hit_detection/pre-serve-candidate-coverage.json) · [宽窗整场验证](../results/hit_detection/wide-full-clock.json)

宽窗模型随后进行了同条件的原片微调对照。维持原 0.26 s 发球遮挡增强时，全局 ±100 ms 为 1288/58/110，F1 为 93.88%，±50 ms F1 为 87.68%，回合内首拍为 107/140。按五场训练比赛统计增加长遮挡样本后，全局 ±100 ms 为 1285/60/113，首拍为 106/140，没有独立收益，两个完全缺失首拍球路的案例仍未恢复。两组用相同父权重、原片、种子及固定验证增强，检查点和阈值各自在验证集选择。新片推理继续冻结采用原片开发表现更好的 `rally_hit_raw.npz`，上述宽窗权重仅归档为实验。[配对训练对照与散列](../results/hit_detection/raw-wide-long-occlusion-comparison.json)

原片入口增加显式 `pose` 模式。在热图恢复基础上，从每个主机位源帧的自动球员框提取肩、肘、腕，要求遮挡期的动作峰同时得到可见球路外推支持，再补入附近没有已有检出的事件。姿态权重、视频、球员框与主机位标记均核验散列。九段开发原片的 4548 帧中仅补入两拍，分别为第 222、527 帧，与复核参考均差一帧。微调模型结合该固定规则，在修订参考上为 152/0/0（±100 ms），136/16/16（±50 ms）；原始参考的 ±100 ms 仍为 149/3/2。规则选择用过开发错误，逐场留一选择几何阈值的结果是 151/0/1，尚不能视为独立达到 100%。移除球路约束会新增 16 次误报。补拍的 `score` 是几何支持度，输出 `score_kind` 区分它与网络分数。[原 v2 消融](../results/hit_detection/wrist-v2-development.json) · [微调模型消融](../results/hit_detection/wrist-raw-development.json)

公开 MP4 入口现可显式选择 v2 权重。`track` 使用自动球心，`heatmap` 加入短缺口热图恢复，`multimodal` 进一步使用球员可及范围、挥拍动作与主机位判断，`pose` 使用上述腕部与球路补拍。遮挡期的挥拍校时要求击球侧证据明确，匹配同一名球员的动作峰。

`multimodal` 与 `pose` 按自动主机位连续段提取特征、校时和去重，再映回原片帧号，以免切镜处的高分峰压掉相邻真实击球。球员缓存以版本、视频散列和内容散列绑定，写入采用临时文件与原子替换，旧版无内容校验的缓存重新生成。被机位判断排除的帧保留在原时钟中并记录数量；评测仍覆盖完整原片，发生在这些帧上的确认触拍会正常计为漏检。

腕峰与球路几何的局部校时另外比较了 111 种开发配置。按源比赛留一选择后，微调模型的 ±50 ms 命中从 136 降至 133，±100 ms 仍为 152，因此保留原有时刻。九段共同选择最优参数只能增加一次 ±50 ms 命中，不构成可迁移的改善。[校时开发对照](../results/hit_detection/wrist-local-timing-development.json)

六段此前未运行击球预测的原片已完成像素参考，包含 61 个定时触拍、1 个确认但只能定位到区间的触拍，以及 1 个存在性不确定事件。福州三段来自原片训练中已见过的比赛，仅属于未见片段；常州女单三段的完整赛事身份尚未确认，比赛隔离状态保守记为未证实。逐片来源、可见证据、历史标注接触和有限的二次复核均随参考记录。[新片参考清单](../configs/hit-events/blind-raw-v2.json)。`scripts.evaluate_hit_native` 要求提供冻结的模型及清单散列，同时可核对代码散列。所有确认区间的漏检都进入总漏报，不确定事件不授予预测命中信用，按原帧时钟同时报告两档容差和各来源分组。

该六片在 `73b87fa` 封存后，从原始 MP4 完整推理，首次 ±100 ms 与 ±50 ms 均为 56 命中、3 多报、6 漏报（含 1 个确认区间），precision 94.92%、recall 90.32%、F1 92.56%，命中点的平均时差为 11.79 ms。常州三片为 23/1/1，福州三片为 33/2/5；仅两片全部正确。此结果已原样提交，之后的错误诊断使这六片成为开发数据，后续改善不能再称同组独立测试。[预测前封存](../configs/hit-events/native-v2-freeze.json) · [首次新片结果](../results/hit_detection/native-v2-first-unseen-clips.json)

同一权重在两场 BFMD test 上也先封存、后执行。±100 ms 回合内为 1896/75/191，首拍 151/190，完全正确回合 84/190；计入窗外的全局结果为 1898/81/189，F1 93.36%。±50 ms 全局为 1732/247/355，F1 85.19%。窗外检出共 8 个，发布数据在人工回合外的可见球心仍为零，因此这只是已提供自动轨迹的整场留出检查，不代表从整场像素识别准备期和死球。加载器的末尾时钟范围可由人工窗口扩展，推理不接收人工窗口或标签；该限制与历史 ContactTCN 暴露均写入封存记录。三场 legacy 尚未开启。[BFMD 封存协议](../configs/hit-events/rally-v2-bfmd-freeze.json) · [首次 BFMD 结果](../results/hit_detection/rally-v2-bfmd-test-first.json) · [执行散列复核](../results/hit_detection/rally-v2-bfmd-test-first.provenance.json)

首轮错误打开后，新增两项开发改进。`rally_hit_camera.npz` 在原五场 BFMD 训练比赛和原九片上增加随机镜头截断，裁剪位置不读取触拍标签，检查点仍由原两场验证比赛决定。该候选在六段已暴露开发片上补回切镜前的一拍，旧九段 ±100 ms 仍为 152/0/0。另以原始可靠球心的上边界离场与回场飞行证据，识别中间短暂静止的假球岛，避免热图把同一假球补回。该清理在 15 段中仅改变常州一片，将误报 249 改为正确的 229，并记录规则版本、拒绝帧与两侧证据，不改原 CSV；纯 `track` 模式保留原输入行为。

两项合用，六段开发片的 ±100 ms 与 ±50 ms 均为 58/2/4，F1 95.08%；旧九段为 152/0/0（±100 ms）、137/15/15（±50 ms）。此时三次主机位低分触拍和一次特写区间仍漏检，两个边界多报仍在。新候选在两场 BFMD 验证的完整时钟全局为 1273/62/125（±100 ms，F1 93.16%）与 1201/134/197（±50 ms，F1 87.89%），没有重开 BFMD test 来选择权重。训练进程在完整写出文件后返回退出码 1、无 traceback，原因未定位；独立模型加载、全部有限张量、散列与 30 次正式推理均另行验证，推理正常退出。[模型开发对照](../results/hit_detection/camera-crop-adaptation-development.json) · [两因素完整对照](../results/hit_detection/camera-stationary-development-factorial.json) · [静止岛合成与实片检查](../results/hit_detection/stationary-flight-development.json) · [训练退出与产物验证](../results/hit_detection/camera-crop-training-verification.json)

裁剪目标随后做了独立审计。旧策略保留源回合标签，导致实际编码窗口外的高斯目标落到边缘：1802 个裁剪编码序列中有 81 个较强边界目标来自窗外，另有 237 帧 offset 被监督指向窗外。新增可选 `--camera-target-policy visible-events-v2` 后，这些监督全部消除；输入特征、有效掩码和 live 目标按位不变，后续触拍也不会被改成发球，默认 v1 保持可复现。对应六轮配对训练的 `rally_hit_camera_visible.npz` 在 15 段完整视频上的预测与 camera v1 逐帧相同；102 个固定裁剪窗口中，增强球心模式的 ±100 ms 从 191/16/22 变为 190/16/23，未显示边界改善。两场验证完整时钟全局仍为 1273/62/125（±100 ms），±50 ms 为 1202/133/196。此次修正消除了目标语义问题，尚未减少完整视频的错误。[训练目标与输入审计](../results/hit_detection/camera-target-audit/README.md) · [裁剪配对结果](../results/hit_detection/camera-visible-window-comparison.json) · [完整视频结果](../results/hit_detection/camera-visible-development.json) · [训练与独立产物检查](../results/hit_detection/camera-visible-execution-verification.json)

剩余三次主视角漏拍另做了视觉研究。三条事后规则各补回同一场比赛的一个案例，开发六片可到 61/2/1；但留出该场后，没有剩余弱阳性可验证规则选择，尚未接入生产。15 段全部无音轨。特写研究发现，双手取最大腕峰会把非持拍臂抬起误作击球，单独用肘伸展也在确认无触拍窗口内产生误候选；二维出射球路外推仍无法可靠定位切镜前的接触。因此没有把 f320 直接移到特写末帧。[弱峰完整消融](../results/hit_detection/weak-visual-development.md) · [特写与负例诊断](../results/hit_detection/closeup-timing-development/findings.md)

下一轮参考另从三场未用于本项目击球训练的比赛中，事先按文件名各取前两片，约 100 秒，共复核 98 个定时触拍、1 个存在不确定事件。参考先行封存，预测尚未开启。来源为新加坡 Chou/Jorgensen、世锦赛 Sindhu/Tai、印尼大师赛 Ginting/Axelsen，身份由官方表与画面共同确认。这些源片属于上游 TrackNet 的训练分区，只能检验击球模型的未见比赛表现，不能宣称整个预训练流水线从未见过这些像素。[新参考及暴露说明](../configs/hit-events/unseen-matches-v3.json) · [预选来源与下载校验](../results/hit_detection/unseen-source-candidates.json)

训练入口现提供可选 `--include-exposed-v2`，明确把首轮已经打开的六片提升为训练资料，原始参考与首次成绩保留。加载器核验冻结清单、原片及原缓存散列，在八个主机位时段内保留原时钟，覆盖全部 61 个确认点；只给确认点附近和明确无触拍窗口监督，不确定事件、区间接触及未审区域屏蔽。1166 个原帧有监督，已确认无触拍的 f0 可作负例，未单独确认的 f320 不被强制当负例。分段记录不使用旧版按局部帧号除帧率的评分函数，训练后仍需对完整原片单独评测。[可选加载器](../scripts/hit_exposed_training.py)

对应六轮配对训练与 camera-visible 对照使用相同原始父模型、种子、学习率和裁剪策略，只增加上述资料。`rally_hit_promoted.npz` 在新增六片上两档均为 59/2/3：补回 126 和 137，却失去原先已命中的 264。旧九片 ±100 ms 为 151/1/1，1_03_02 的参考 76 被定位到 79，超过容差；±50 ms 为 138/14/14。全部 15 片现在均为训练数据，此结果仅说明训练行为，未达到零错，也没有替换默认模型。[训练片完整比较](../results/hit_detection/promoted-v2-development-comparison.json)

对上下文漂移的分解确认了另一个机制：相同局部输入只增减远处帧，时间维 GroupNorm 就会改变窗口中心的卷积表示。102 个固定窗口中，单独改变归一化统计引起的中心击球 logit 绝对变化均值为 0.217；五场训练比赛的另 15 个回合复现了这一点。逐帧按通道归一化可消除卷积中心的这部分变化，双向循环层仍受上下文影响。旧权重直接换归一化不构成准确率对照，下一步需独立版本与配对训练。[机制实测及兼容设计](../results/hit_detection/norm-scope-development.md)

可选逐帧归一化现使用独立模型版本 3，必须带 `norm_scope=frame`；历史版本 2 保持 `temporal`，不兼容的版本/标记组合会被拒绝。训练新增 `--norm-scope frame`，微调时只改变学生，提供辅助软目标的父模型不变。71 项回归通过；三个历史权重在 18360 帧上的所有头输出及 596 个事件与改动前逐值相同。公开视频与 BFMD 入口均识别新版本，输出记录版本与 scope，旧权重仍可按原方式使用。[兼容性实测](../results/hit_detection/norm-scope-v2-compatibility.json)

逐帧归一化的六轮配对训练已完成产物评估。原九片在 ±100 ms 下为 152/1/0，新增六片两档均为 61/1/1；完整 15 片仍有两次多报和一次漏拍。两场 BFMD 验证完整时钟的 ±100 ms 从 1273/64/125 变为 1276/62/122，但 ±50 ms 从 1201/136/197 退到 1192/146/206。102 个固定裁剪窗口的增强球心结果改善到 198/17/15（±100 ms），边缘误报仍在。训练保存后仍异常退出，独立权重校验与正式推理正常退出；不将产物可用等同于训练进程正常结束。未替换默认权重，也未打开新测试池。[完整对照与执行证据](../results/hit_detection/promoted-frame-development.md)

三个福州完整回合另完成全部 58 拍的源像素复核：28 拍可给代表帧，30 拍仅能给保守区间；19 个旧帧在复核区间外，全部属于此前按回合偏移生成的标签。这是有历史错误暴露的开发审定，原参考和旧成绩保留，当前配对训练未使用新建议。主代理二次核验 21 项，覆盖全部 19 个区间外旧帧，并非两人都审了全部 58 拍。[完整证据、范围与复现](../results/hit_detection/fuzhou-reference-review/README.md)

复核区间的敏感性评估保留原预测，分别计算距区间最近端和最远端的误差。三个候选按最近距离都能达到这 58 拍零错，但这只是事后乐观界，不能作为目标完成证据；逐帧模型在 ±100 ms 最保守口径为 57/1/1，±50 ms 为 45/13/13。四个区间宽达 120 ms，本身不足以保证 ±50 ms 定时。[原始点、代表帧与区间上下界](../results/hit_detection/fuzhou-reference-sensitivity/model-sensitivity.md)

直接关闭发球加分没有改变 15 片的事件帧，并使 BFMD 验证多漏拍，故未采用。固定等权混合时间归一化与逐帧归一化四个成员，也未同时保住两个模型各自找回的弱拍：新增六片变为 60/2/2，两场验证 ±100 ms 为 1266/59/132。因此保留单独逐帧模型作为研究候选，没有新增混合模型格式。[发球消融](../results/hit_detection/promoted-frame-serve-ablation.md) · [固定混合完整对照](../results/hit_detection/mixed-norm-development.md)

逐帧模型训练上限延长到 12 轮后，选中第 10/8 轮，余弦学习率周期也相应延长。两场完整时钟验证为 1278/63/120（±100 ms）和 1195/146/203（±50 ms）；固定裁剪窗口为 201/16/12（±100 ms）。原九片为 151/1/1，新增六片仍为 61/1/1，弱拍之间仍有得失。旧参考和新复核建议继续分开，默认模型未更换。[12 轮对照](../results/hit_detection/promoted-frame12-development.md)

训练另提供显式 `--fuzhou-review`，核对冻结像素审定和原始源身份后，将三段福州的 58 个硬点改为 28 个可靠代表点；30 个区间事件删除硬点，并把旧帧及新区间的包络扩 ±120 ms 后屏蔽损失，不标为负例。已有屏蔽不重新开放，f453 仍因旧争议掩码不参与监督。真实加载新增屏蔽 269 个源帧，原输入和其他记录不变；原九片的训练前后诊断仍按旧参考计算。默认不启用。87 项回归通过，包括非均匀时钟、离拍目标偏移、零梯度、源篡改拒绝和训练入口隔离。[真实加载审计](../results/hit_detection/fuzhou-reviewed-training-overlay.json) · [可选监督覆盖](../scripts/hit_reviewed_training.py)

该监督覆盖的六轮配对训练，使福州 58 拍在复核区间的最保守 ±100 ms 口径下达到 58/0/0，独立匹配核验的最差距离为 80 ms；28 个代表点的精确帧从 18 提升到 20。这是使用了复核监督的训练内结果。原参考上的九片成绩为 150/2/2，新增六片仍为 61/1/1，两场完整验证为 1275/62/123（±100 ms），尚未达到整体目标。3957 个训练输入的配对审计确认特征按位相同，只有福州的击球/偏移目标和掩码变化。退出跟踪进一步确认训练函数及退出回调正常返回后，进程仍返回 1，原因继续定位。[配对结果与限制](../results/hit_detection/frame-reviewed-development.md)

仅在原两场验证上做更细的完整策略网格后，六轮模型的阈值选为 0.43：新增六片变为 62/1/0，完整验证 ±100 ms 为 1286/67/112，召回增加同时误报增多。十二轮模型选择 0.455，15 片事件不变。CPU/CUDA 对同权重和输入的复测发现两个分数跨越 0.45 阈值，解释了训练期与 CPU 重算的微小计数差；没有猜测具体底层算子，也没有改默认策略。[细网格与设备对照](../results/hit_detection/decoder-fine-development.md)

边缘姿态研究还发现，高腕速不能可靠排除片头多报：窗口内的随挥可能来自刚发生在窗口外的真触拍，强制动作门槛又会丢掉姿态缺失的真拍。暂未加入姿态硬拒绝规则。[完整边缘候选证据](../results/hit_detection/pose-edge-development.md)

对齐代码会把可见离拍第 0 帧换算得到的视觉第 −1 帧截回第 0 帧。该机制解释了福州片头误报，也保住了一个裁剪起点的真实击球；按连续时刻是否越界同样不能区分。删除所有这类事件会在 102 个增强轨迹窗口中减少 12 次误报、增加 1 次漏拍，因此没有直接加入删除规则。内部切镜没有此类样本，尚不能验证跨镜重映射。[逐事件边界审计](../results/hit_detection/visual-boundary-clamp-development.md)

原随机裁剪已有 490 个片头飞行负例，按视觉触拍的不确定包络进一步收紧后为 468 个，不能归因于完全缺少负例。新增可选 `--boundary-negative-views 1`，仅从五场 BFMD 训练比赛的原始回合中，以独立种子选取片头可见且前 120 ms 安全的飞行片段；452 次抽样中 451 次通过，1 次被清理器拒绝后不重抽，9 回合无候选。新增序列只追加到原 3957 条样本末尾，真实两轮重算确认原输入、标签、顺序和随机增强全部不变。默认关闭，尚不据此宣称准确率改善。[规则、来源与真实前缀核验](../results/hit_detection/left-boundary-training-audit/findings.md)

训练收尾异常已用原生子进程缩小到本机 Windows CUDA 的 cuDNN GRU 训练及非零 dropout 路径：纯 PyTorch 小样正常返回后出现 `0xc0000409`，只在 GRU 内关闭 cuDNN 则三次 AdamW 更新正常退出。新增默认 `--gru-training-backend auto` 保留 dropout 和卷积的 cuDNN，CPU 和推理路径不变；两个历史模型的八组 CPU/GPU 推理逐位一致，99 项回归通过。该状态码本身不证明具体底层故障，历史完整训练退出码 1 仍原样保留。不同训练后端会改变数值及随机执行，边界负样本实验因此另跑同后端基线。[修复、对照和复现](../results/hit_detection/gru-training-backend-audit/README.md)

同后端基线与边界负样本组的完整六轮训练均正常退出。15 段训练原片按既有参考在 ±100 ms 下从 212/2/2 变为 214/2/0，补回第 126 帧，但曼谷第 53 帧与福州片头第 0 帧仍多报；尚未达到零错。两场完整验证从 1275/66/123 变为 1276/64/122。固定增强窗口的左边缘多报从 16 降至 10，同时少命中一拍，总计从 199/17/14 变为 198/13/15。按冻结福州复核区间的保守 ±100 ms 口径，基线 58/0/0、增强组 57/1/1，说明旧点参考的增益不等于像素复核定时改善。两组都另行通过原生时钟复算和真实 MP4 命令行入口检查；默认权重未更换，未重开独立测试池。[完整配对结果、限制和复现](../results/hit_detection/native-backend-boundary-development/README.md)

固定交换上述两组解码参数后，15 段完整视频的事件帧对每个模型都完全不变，说明曼谷误报回来与第 126 帧恢复跟随本次权重变化。增强窗口的左边缘 TP/FP 也仍分别为 11/16 与 10/10。候选曼谷误报的综合分数为 0.4612，高于真实第 126 帧的 0.4538；片头误报更高达 0.5358，单纯提高全局阈值不能同时保住这拍并删掉两次多报。负样本训练对真实边缘峰和片头假峰的击球头都下压约 0.076，需继续检查边界监督的区分能力。六个对照进程全部正常退出，原策略格逐项复现；未据此更改默认参数。[四组交叉与邻域头输出](../results/hit_detection/native-policy-factorial/README.md)

继续开发不依赖用户提供原视频。已审计现有媒体及一个公开小样：本地多数新媒体没有拍声或精确触拍标签，小样有音轨和七个触拍标签，但原始时间戳存在重复及倒退，暂不纳入训练或时间精度评分。源字节、逐帧时钟和像素支持区间分别保留。[补充数据审计](../results/hit_detection/supplement-source-audit/findings.md)

容器、demux 包和解码显示帧的独立核验确认，小样的坏时钟来自源文件内部 GOP 边界。按时钟预选的两个单调片段合计覆盖七拍，可作为未来分段视觉训练候选；它们不能拼接成连续时钟，容器音画对应也不等于已验证拍声同步。生产入口继续拒绝原片非单调时间戳。[时钟证据与复现](../results/hit_detection/supplement-clock-audit/findings.md)

学习式手臂修正可通过可选 `--arm-model` 启用，必须使用 `--mode pose`，并搭配修正权重绑定的原轨迹模型。权重包保存已选定的修正强度，缺少可靠姿态时不修正原分数。下面的几何模型在 15 段已用于训练的视频上达到 ±100 ms 的 214 命中、1 误报、0 漏报；福州片头误报及 BFMD 开发比赛漏检仍待解决，不能称为独立测试达到 100%。130 项回归、60 组视频 API 对照和相同线程配置下的 CLI 对照通过，默认模型未更换。[便携权重、限制和完整复现](../results/hit_detection/arm-motion-video-v1/README.md)

```powershell
python -m badminton.hit_video "比赛片段.mp4" --device cpu --model results/hit_detection/native-backend-boundary-development/boundary/rally_hit_native_boundary.npz --mode pose --arm-model results/hit_detection/arm-motion-video-v1/static_geometry.npz --output hits-arm.json
```

新的轨迹与手臂联合校准可通过 `--fusion-model` 使用。两个便携包固定各自选定的阈值，检查基座与特征版本，并在输出 JSON 中记录来源。219 项接入回归、45 组真实视频 API 事件列表和两组实际 CLI 完整报告通过核对；复用已验证的自动像素观测缓存。两个模型在 15 段训练视频上均为 ±100 ms 的 214/0/0，±50 ms 仍为 200/14/14；BFMD 开发比赛仍有误漏报。不能将训练片成绩视为总体 100%。[便携包、完整结果与使用限制](../results/hit_detection/trajectory-fusion-video-v1/README.md)

背景约束模型已完成另三场比赛六段原片的首次冻结评估：±100 ms 为 97/2/1（precision 97.98%、recall 98.98%），±50 ms 为 96/3/2。方案在推理前提交并推送，全部特征从 MP4 自动提取，评分经独立匹配复算；冻结前最新 232 项回归通过。两次发球偏早，另一额外预测位于未能确认是否击球的既有区间。上游 TrackNet 可能见过原片，结果只支持击球头的比赛迁移范围，目标仍未达到。[首次报告、范围和错误追踪](../results/hit_detection/unseen-matches-v3-first/README.md)

```powershell
python -m badminton.hit_video "比赛片段.mp4" --device cpu --model results/hit_detection/native-backend-boundary-development/boundary/rally_hit_native_boundary.npz --mode pose --fusion-model results/hit_detection/trajectory-fusion-video-v1/background.npz --output hits-fusion.json
```

原时钟评分入口 `scripts.evaluate_hit_native` 同样支持 `--fusion-model` 或 `--arm-model`，需提供对应 `--expect-fusion-model-sha256` 或 `--expect-arm-model-sha256`，与原基座及代码哈希分别冻结。232 项回归和四组训练视频 CLI 事件/评分对照通过。[冻结参数、来源核验与评估示例](../results/hit_detection/native-fusion-evaluator-v1/README.md)

事件残差树可选 `--tree-model`，与其绑定的 `--fusion-model` 同时使用，仍要求 `--mode pose`。树包固定自己的选定阈值，并核验原轨迹模型、背景融合包及特征版本；默认不启用。原生评估还需提供 `--expect-tree-model-sha256`，并核对预测内的两层模型绑定及评估前后文件散列。接入回归已扩大至 289 项，开发准确率与入口验证分别记录，不能将已使用原片称为独立测试。[便携树包、命令及真实入口核验](../results/hit_detection/tree-video-v1/README.md)

固定第 285 轮树模型继续分解剩余错误：两场开发比赛 ±100 ms 为 1305/61/93，其中 81 次漏检的局部峰低于阈值；取消阈值会新增大量错误，结果为 1361/3209/37。原 102 个增强轨迹裁切窗口为 201/10/12；只在诊断中使用完整原片上下文、保持窗口计分域不变，结果变为 212/7/1。这说明上下文截断影响了多处漏检，但不能以窗外观测替代真正裁切输入的成绩。408 份旧裁切输出精确重放、1632 组窗口匹配与 252 次阶段匹配独立核对通过；原参考、默认模型及首次独立测试保持不变。[逐事件阶段、上下文对照与限制](../results/hit_detection/tree-candidate-stages-v1/README.md)

当前树随后增加了只来自原九段训练片的随机裁切监督：432 份原始／增强轨迹输入，位置不读标签并排除原诊断窗口，裁切后重新计算全部时间特征。配对两组各续训 80 次，原样对照精确重放已有的 35 次更新；完整回归 297 项通过。裁切组选中第 361 轮、阈值 0.75，两场开发 ±100 ms 为 1302/57/96，减少误报但增加漏检。15 段完整训练原片仍为 214/0/0，±50 ms 从 201/13/13 改善为 203/11/11；原增强轨迹诊断窗口从 201/10/12 变为 201/6/12，但原轨迹窗口新增两次漏检。该改动保留为实验，默认包及首次独立测试未改。[裁切监督、配对训练与完整核验](../results/hit_detection/tree-crop-development-v1/README.md)

后续固定权重 × 阈值对照确认，上轮选定配置新增的 3 次 BFMD 漏检由提高阈值引入；同为 0.70 时裁切权重命中数不变、误报多 2，不能将配置差别全归因于训练权重。正组时刻审计又发现 245 个已有候选的孤立输出超出当前参考 50 ms，涉及 233 组，每组均有其他对时成员。136 组完整来源匹配、2856 组窗口匹配和 11442 个正组最大值独立核验通过。[固定阈值与监督时刻审计](../results/hit_detection/tree-alignment-audit-v1/README.md)

据此只过滤原正组的错时成员，保持全部 5721 个触拍组、189013 行输入、负组及先验不变，并比较可选的组内时刻排序损失。两组各训练 80 次，305 项回归通过，162 个新检查点和全部提议完整重放。过滤组选定 325 / 0.80，两场开发 ±100 ms 为 1298/49/100、±50 ms 为 1208/139/190；15 段训练原片为 214/0/0 与 203/11/11。排序组选回起点 285，未改善选模指标；过滤方案在固定原轨迹窗口又少命中，尚无全面收益。默认模型及原首次六片报告保持不变，100% 目标仍未达到。[正组时刻配对训练与独立核验](../results/hit_detection/tree-positive-timing-development-v1/README.md)

进一步固定原事件目标，比较树深 4 / 8 与最小叶子 128 / 32，复用旧对照、另训练三组各 80 轮。更深的树把同轮次、同阈值的 BFMD 训练漏检从 48 降至 19，但开发漏检从 96 增至 98，说明训练拟合收益尚未迁移。8 层 / 128 的选定配置为 348 / 0.70，开发 ±100 ms 1303/52/95、±50 ms 1210/145/188；15 段训练原片为 214/0/0 与 202/12/12，裁切窗口仍有退化。新逐行诊断确认原损失允许更好的训练组分离，但它直接使用训练分组，绝非可推理模型或 100% 事件准确率。完整 311 项回归、243 个检查点、240 次提议及独立匹配通过；区间适配器的一次名称错误与修正记录完整保留。默认权重和首次独立测试未改。[容量对照、逐行诊断与完整记录](../results/hit_detection/tree-capacity-development-v1/README.md)

固定父树与深树、阈值均为 0.70 后，对原 102 个裁切窗口逐项替换分数组成和输入特征：当前帧的击球与回合分数本身也随裁切变化，不能只归因于前后采样超出窗口。仅替换当前四个分数主要减少多报；仅替换其他时刻反而增加多报，击球分数及联合校准值得优先修正。全部对照使用完整原片信息作解释，不能算作有效裁切成绩或部署改进。408 份真实裁切输出精确复现；主诊断和追加拆分分别通过 15504 与 4896 组独立匹配核验，原训练行的全部树路由也独立重放。本轮仅诊断，默认权重、参考和首次独立测试保持原样；执行前拼写错误及两次原生失败记录一并归档。[裁切分数、特征与边界诊断](../results/hit_detection/tree-feature-audit-v1/README.md)

随后直接微调基础网络，配对比较裁切教师与完整上下文教师；两组输入、批次、步数和解码参数相同，只有新增裁切序列的四头软目标不同。完整教师选中第 2 轮，BFMD 开发 ±100 ms 从父模型 1276/64/122 变为 1282/65/116，±50 ms 却从 1199/141/199 退为 1195/152/203。15 段训练原片为 214/1/0 与 199/16/15，增强裁切窗口为 199/12/14 与 180/31/33。回合分数的裁切漂移减少约 30.6%，击球分数仅减少约 1.3%，对原完整教师的击球分数误差反而略增，下一轮需单独检验击球目标与时刻约束。318 项回归、全部原监督张量重建、24 个权重检查、独立匹配和三次 MP4 CLI 对照通过；一次 JSON 元组／列表比较失败及修正保留。新基础权重保留为实验，不绕过旧融合／树包的模型绑定，首次独立结果未重开。[完整上下文蒸馏、配对结果与限制](../results/hit_detection/context-distillation-development-v1/README.md)

继续用相同训练数据强化单击球头，并配对加入父模型偏移保持先验后，两组均选中第 3 轮。约束组 BFMD 完整开发比赛为 1285/67/113（±100 ms）和 1201/151/197（±50 ms）：相对父模型净少漏 9 拍、多报 3 次，50 ms F1 仍较低。15 段原片按旧点参考均退为 213/3/1 与 197/19/17，但新增旧点漏检是预测由第 77 帧移至第 79 帧；既有像素复核给出的区间为 78–80 帧，旧第 76 帧在区间外。福州 58 拍最保守 100 ms 因而改善至 58/0/0，50 ms 仍为 45/13/13；两套口径同时保留。偏移约束减小峰处漂移，却加大裁切击球分数漂移，尚非整体零错方案。324 项回归、24 个权重、全量批次、独立事件匹配和三次 MP4 CLI 对照通过；父模型存档比较的元组／列表差异已独立逐值核实，原失败与仅改序列化比较后的重跑均归档。默认模型与首次独立结果不变。[击球头、时间偏移与像素区间对照](../results/hit_detection/hit-focused-distillation-development-v1/README.md)

为两组新基础权重重新训练绑定的轨迹／手臂融合层后，完整教师组选中 24 轮 / 0.75，偏移约束组选中 36 轮 / 0.70。两场 BFMD 开发比赛的 ±100 ms 分别为 1298/58/100、1299/61/99，旧基础融合对照为 1298/64/100；±50 ms 分别为 1203/153/195、1212/148/186，对照为 1209/153/189。两组在 15 段训练原片均为 214/0/0 与 201/13/13，但固定原轨迹窗口均比对照少命中一拍，尚无全面改善。同轮次、同阈值的追加比较及逐拍得失另存，未据此重新选模。331 项回归、原对照第一轮精确重放、82 个新检查点、全部阈值评分独立匹配及三组真实 MP4 CLI 通过。本轮未包含树残差，新融合包严格绑定对应基础模型；默认模型、原参考和首次独立结果保持不变，100% 目标尚未达到。[融合重训、完整比较与可运行权重](../results/hit_detection/fusion-rebase-development-v1/README.md)

```powershell
python -m badminton.hit_video "比赛片段.mp4" --model results/hit_detection/rally_hit_v2.npz --mode multimodal --output hits-v2.json
python -m badminton.hit_video "比赛片段.mp4" --model results/hit_detection/rally_hit_raw.npz --mode pose --output hits-pose.json
python -m scripts.audit_hit_full_clock --output data/work/hit_v2_audit/full-clock.json
python -m scripts.train_hit_rally --context-padding --output data/work/hit_v3_context/rally_hit_context.npz --epochs 14
python -m unittest scripts.validate_hit_detector scripts.validate_hit_rally scripts.validate_hit_kinematics scripts.validate_hit_video scripts.validate_hit_wrist
```

在两场留出的全英公开赛男单比赛上，2,087 个有人工时间标记的击球中，检测器在 ±100 ms 内找回 1,850 个，多报 136 个，漏报 237 个。190 个回合中有 57 个做到了每拍都找回且零误报。原片对照显示，发球前的多报明显减少，首拍漏检和逐帧定位仍会影响三维航段的划分。

## 检查自己的视频

在仓库根目录使用 Stage 7 环境运行，可传单个本地 MP4。

```powershell
python -m badminton.hit_video "比赛片段.mp4" --output hits.json
```

新环境先运行 `python -m pip install -r requirements-stage7.txt` 和 `python scripts/stage7_fetch_tracknet.py`。击球模型随分支提供。程序在本机从像素提取 TrackNetV3 球心，自动选择 GPU 或 CPU，支持 `--device cpu`。时序模型在 CPU 上运行。第一次处理按视频散列缓存逐帧观测和热图，长录像的存储开销较大。已有 Stage 7 缓存可通过 `--cache-dir 路径/shuttle` 复用，程序会核验源片和观测文件散列。

输出包含视频和模型的 SHA-256、原片总帧数、有球心的帧数、时间基准，以及每个击球的零基 `frame`、`time_s` 和 `score`。默认采用通过原片检验的视觉时刻校准，同时保存未校准的 `peak_frame`、`peak_time_s`。加 `--timing peak` 可返回原始峰值时刻。加载不同权重时应选用原峰模式。时钟优先使用相对首帧的解码 PTS，退回容器帧率时在 `time_source` 中注明。分数只用于候选排序。无有效球心返回 `no_visible_shuttle`，有观测但没有入选事件返回 `no_hits_detected`。这是离线检测入口，已有三维实验继续按各自封存的事件序列复现。

## 方法与模型选择

对每一帧，在前后 105、180、310 ms 的多个窗口分别用实际观测拟合二维飞行方向、速度和残差，记录缺测状态。相邻有效点超过 240 ms 即断开；短缺口内的候选还需满足两侧和邻近观测条件。时序卷积模型在每段内部按约 30 Hz 读取特征，上下文给出一个击球分数，再映回实际源帧。相隔 270 ms 以内的峰只留下分数较高者，分数下限为 0.56。快于这个间距的连续击球可能被合并。[共用运动特征](../badminton/hit_detector.py) · [时序模型](../badminton/hit_tcn.py)

采用 BFMD 官方自动球心和人工击球标签，划分以整场比赛为单位。5 场训练含 461 回合、5,294 拍。2 场验证含 140 回合、1,398 拍。全英决赛和另一场半决赛用于盲测。旧回放中 Kapal、Victor、Yonex 所在的三场比赛整场隔离。训练对球心加入丢点、噪声和跳点，验证时使用单独固定种子的同类扰动。先对各验证比赛等权，再对原始与扰动条件等权，±100 ms 下树模型 F1 为 86.75%，时序卷积为 89.99%。开盲前在 Git 提交 `9f45c4d` 固定了后者及阈值。比赛 ID 和源文件散列在 `1ed1edb` 已固定。[评测约定](../configs/hit-events/protocol.md) · [树模型验证](../results/hit_detection/temporal_hit_model.validation.json) · [卷积模型验证](../results/hit_detection/temporal_conv.validation.json) · [BFMD 数据及研究使用条件](https://ning-d.github.io/BFMD-Dataset/)

## 两场全英盲测

每场在连续的发布方轨迹上跑一次，之后才用人工回合窗口做一对一匹配。precision 表示报出的击球中有多少命中，recall 表示实际击球中找回多少。平均时差只计命中。

| 比赛与容差 | 命中 / 多报 / 漏报 | Precision | Recall | F1 | 平均绝对时差 | 零错回合 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 石宇奇–李佳豪，决赛，±100 ms | 706 / 41 / 79 | 94.5% | 89.9% | 92.2% | 19.8 ms | 27/78 |
| 石宇奇–李诗沣，半决赛，±100 ms | 1,144 / 95 / 158 | 92.3% | 87.9% | 90.0% | 19.8 ms | 30/112 |
| 合计，±100 ms | 1,850 / 136 / 237 | 93.2% | 88.6% | 90.8% | 19.8 ms | 57/190 |
| 合计，±50 ms | 1,651 / 335 / 436 | 83.1% | 79.1% | 81.1% | 12.9 ms | 18/190 |

**每回合第一拍尤其难。** 在 ±100 ms 下，第一拍只找回 123/190（64.7%），后续击球找回 1,727/1,897（91.0%）。两场的 61,289 个回合帧里有 58,413 帧带可用球心。发布方在人工回合外提供的有效球心数为零，窗外检出也是零。这组结果能衡量回合内识别；要估计转播准备期、死球或重播中的误报，需要从原片重新运行检测器。[逐场逐回合评分](../results/hit_detection/bfmd-blind.json)

## 从原片检验

本节比较第一轮冻结的原始峰值，使用 `--timing peak` 可复现。历史独立组为同一场女子单打的两段录像，27 个可定时击球。其中一段开头已经在飞行，含两处剪切和无法定时的回球。各模型用同一批原片自动观测计分。下表的“全观测”指保留原协议主视角内所有可用源帧，“遮帧”指再屏蔽每四帧中的一帧。

| 输入与容差 | Stage 7 命中 / 多报 / 漏报 | Stage 7.5 命中 / 多报 / 漏报 | 新模型命中 / 多报 / 漏报 |
| --- | ---: | ---: | ---: |
| 全观测，±100 ms | 25 / 6 / 2 | 24 / 28 / 3 | **25 / 2 / 2** |
| 遮帧，±100 ms | 25 / 7 / 2 | 26 / 28 / 1 | **26 / 2 / 1** |
| 全观测，±50 ms | 25 / 6 / 2 | 23 / 29 / 4 | **14 / 13 / 13** |

在第一段中，真发球约在 10.98 s。Stage 7.5 在开球前多报 4 次；新模型在准备期没有多报，也漏掉了真正的发球。全观测组命中事件的平均绝对时差从 Stage 7.5 的 14.4 ms 升到 46.7 ms。三维求解若需要逐帧触拍边界，这个退步仍然重要。[完整对照与逐片结果](../results/hit_detection/historical.json)

![同一条时间轴上的参考击球、Stage 7.5 与新模型。绿色为容差内命中，叉号为多报。](../results/hit_detection/serve-timeline.png)

其他真实样本的结果如下，均用 ±100 ms。按来源分列可看出跨比赛差异。

| 样本与参考来源 | 命中 / 多报 / 漏报 | 观察 |
| --- | ---: | --- |
| Stage 7.5 四段诊断片，全观测 | 48 / 0 / 3 | 曼谷、Victor、Yonex 全部找回；Kapal 漏 3 拍。这里仅验证击球，Yonex 的三维标定仍失败。 |
| 两段福州加一段曼谷，原录像复核参考 | 40 / 2 / 4 | 曼谷 `1_05_02` 的 26 拍全部命中；两段福州的片头发球被剪掉，没有可靠时刻。 |
| 曼谷 `1_02_00`，模型辅助复核参考 | 22 / 0 / 0 | 有 22 拍，参考时刻曾借助运动转折。 |
| Stage 1 三个完整福州回合，重新从 MP4 提取 | **38 / 11 / 20** | 58 拍来自 ShuttleSet 事件对齐，16 拍逐拍复核、42 拍沿用回合偏移，分别找回 10 和 28 拍。25 fps 的源片一帧为 40 ms，三个回合内已匹配事件平均分别晚了 40、34、37 ms。 |
| 历史女单比赛另一个回合 `1_02_01`，新原片复核 | 6 / 0 / 0 | 单次独立 AI 辅助复核，误差约一至两帧。对末尾已确认死球的 30 帧和中间球飞出画面的 12 帧均无检出。 |
| 此前未用的澳洲男单，周天成–乔纳坦，两段斜机位 | **27 / 0 / 1** | 两段分别命中 15/16、12/12。唯一漏拍在遮挡的第 322 帧，两个发球都找回。已复核的准备、出画、死球窗口均无误报。收紧至 ±50 ms 只命中 14/28。 |

福州三段在 ±100 ms 下合计 F1 为 71.0%。为区分击球测时与视频对齐问题，我们逐段将自动球心同源片人工球心比对。在前后各两帧都有人工坐标的共同帧上，同帧配对的中位距离均为 2.0 px，向前或向后错一帧增至 8.4–10.8 px。这支持球心文件与原片按同帧读取；事件时间偏差仍需单独解决。[逐拍输出、错误帧及像素对时](../results/hit_detection/raw.json) · [女单原片复核依据](../configs/hit-events/extra-review.json) · [福州事件对时方法](stage1.md)

澳洲两段在第一轮结果之后追加，从官方 `Test/match1` 按文件名字典序取前两段，与上文女单 `Professional/match1` 是不同比赛。逐拍时间来自独立代理对比赛画面和原始人工球心的单次复核，模型预测没有提供给复核者。参考在打开两片的击球检测结果前已推送。[澳洲逐拍复核和源片散列](../configs/hit-events/extra-match.json)

## 原始视频的触拍时刻校准

多个原片上，模型检测到击球后，其分数峰常比画面中可见的触拍晚。我们在已经打开的三场比赛共六段原片上，用 71 对命中事件估计一个偏差。各场先取有符号误差中位数，女单为 +33.37 ms，福州为 0 ms，曼谷为 +33.33 ms。三场等权后，将原峰提前 33.33 ms，再取同一段有效观测内最接近的源帧。这个步骤只校准时刻，各候选分数和击球总数均保留。[校准依据和逐事件偏差](../results/hit_detection/raw-timing-calibration.json) · [第二轮验收约定](../configs/hit-events/timing-protocol.md)

校准量在 `fc3c38e` 封存。在两场新比赛各取字典序前两条原片，从像素运行完整检测。四条原片的独立盲态复核共确认 42 拍，其中 39 拍可给代表帧，另三拍因遮挡或出画只能给出时间范围。表内命中、多报、漏报按 39 个可定时事件统计。范围内得到的一个检出另计，两种时刻模式都找回了三个范围中的两个。

| 验收范围 | 容差 | 原峰 命中 / 多报 / 漏报 | 校准后 命中 / 多报 / 漏报 |
| --- | ---: | ---: | ---: |
| 周天成–王子维，两段 `Test/match2` | ±100 ms | 14 / 2 / 2 | 14 / 2 / 2 |
| 印尼转播，两段 `Professional/match2` | ±100 ms | 22 / 2 / 1 | 23 / 1 / 0 |
| 两场合计 | ±100 ms | 36 / 4 / 3 | **37 / 3 / 2** |
| 两场合计 | ±50 ms | 24 / 16 / 15 | **35 / 5 / 4** |

新比赛在 ±50 ms 下的 F1 从 60.8% 提高至 88.6%；在 ±100 ms 下，已匹配事件的平均绝对时差从 40.8 ms 降至 18.0 ms。两场分别满足预定的 ±100 ms 命中数条件，因此本地原片入口默认使用校准时刻。两场的参考来自对原片及人工球心的单次独立 AI 辅助复核。对 BFMD 发布方球心仍使用该数据源验证过的原峰时钟。[四段逐拍结果](../results/hit_detection/timing-test.json) · [周天成–王子维逐拍复核](../configs/hit-events/timing-test.json) · [印尼转播逐拍复核](../configs/hit-events/timing-test-professional.json)

同一校准回看三个福州完整回合，58 拍命中 41 拍，仍多报 8 拍、漏 17 拍。对遮挡首拍、没有足够球心的片段和不同机位，目前还不能自动保证完整回合每拍正确。福州这场的另外两个回合参与过校准，不能用它代替四段新片的验收。[已知原片的校准输出](../results/hit_detection/raw-visual.json)

## 复现

Python 3.12，原片运行环境见 `requirements-stage7.txt`。重训及运行训练脚本中的模型选择另需 `scikit-learn==1.9.0`。下列命令从发布方获取研究数据，并用冻结权重复算各组指标。下载文件仅保存在本机。

```powershell
python -m scripts.hit_training_data --split train --fetch
python -m scripts.hit_training_data --split validation --fetch
python -m scripts.hit_training_data --split test --fetch
$modelHash = '530fd6b506ec2b833f07c60f3d03949e70c496689053e72bfc16eedee1582845'
python -m scripts.evaluate_hit_bfmd --expect-sha256 $modelHash --output results/hit_detection/bfmd-blind.json
python -m scripts.evaluate_hit_video
python -m scripts.validate_hit_detector
python -m scripts.plot_hit_comparison
python -m scripts.calibrate_hit_timing
python -m scripts.evaluate_hit_timing --fetch
```

运行两场时刻校准验收前，需要按上文获取 TrackNet 权重。复现福州等 MP4 组还需按 [Stage 1](stage1.md) 获取福州原片及 ShuttleSet 标注，再执行 `python -m scripts.evaluate_hit_raw --expect-sha256 $modelHash --fetch-review-video`。加 `--timing visual` 可复算该组的校准输出。重训可分别运行 `python -m scripts.train_hit_detector --output data/work/hit_detection/tree.npz` 与 `python -m scripts.train_hit_tcn --output data/work/hit_detection/conv.npz`。
