边缘训练覆盖审计与补样接线（仅开发训练数据）

现有随机镜头裁切已经包含相当数量的左边缘负例，不能把问题归结为完全缺少这类样本。更直接的现象是：同一段飞行一旦从中间截断，入射上下文消失，原本运动中的帧在若干特征上表现为零速度或缺失。补样应覆盖这种输入变化，并保留真实边缘击球的训练样本，不能把“帧 0”变成推理时拒绝规则。

本轮只读取原 5 场 BFMD train：indonesia_chen_vitidsarn、indonesia_shi_antonsen、malaysia、malaysia_shi_li、china_shi_wang。没有读取 BFMD validation/test/legacy，也没有对新 v3 运行预测。数值诊断只用现有 frame6 权重，在 CPU 单线程运行；它们是训练样本诊断，不是独立准确率。BFMD 轨迹本身受发布者人工回合窗限制，这一上游局限仍存在。

严格重放训练中的固定随机流程：461 回合 × native/stress/raw-domain-1/raw-domain-2，每个 variant 一次 camera crop，共 1,844 个裁切。原 seed=7613，camera seed=7916，补样单独 seed=8017。camera RNG 从未因新提案消耗额外随机数；前后所有裁切范围、时钟和轨迹散列的汇总一致：`d50b7c08a6f9a9974b7249d7b3a9a5bccc7f8528fee480f9a756329018ddc624`。

| 指标 | 数量 |
|---|---:|
| 实际截掉左侧源帧 | 1,220 / 1,844 |
| 裁切首帧原始球心可见 / 清理后可见 | 836 / 831 |
| 没有可编码 macro 的裁切 | 47 |
| 第一 macro 从裁切帧 0 开始 / 从之后开始 | 1,089 / 708 |
| 帧 0 可见、清理后仍可见、回合中、距发布者击球标签 >100 ms | 490 |
| 再考虑视觉触拍可比 departure 标签早 40 ms 的保守包络 | 468 |
| 整个前 120 ms 都距该视觉包络 >100 ms | 379 |
| 原随机集合第一 macro 的 hit target≥0.5 / serve target≥0.5 | 39 / 13 |

490 个标签定义的负例分布在全部 5 场中，数量为 83、107、100、100、100；按 native/stress/raw-domain-1/raw-domain-2 则是 143、112、108、127。原数据构造只采样一次，因此多训练几个 epoch 会重复这批相同裁切，而不会自动获得新的边缘位置。

所有 490 帧在原父序列中都位于 macro 内部。裁切后，五个尺度的“包含当前帧”的入射线性拟合只剩一个样本，于是速度为 0，且该值仍被标为已观测；100/220 ms 左向位移也为 0。严格排除当前帧的入射拟合和 past_std 则缺失，进入网络时是值 0、观测 mask 0。`time_since_first_visible` 也从原内部位置归零。不是整条输入向量清空：球的位置、出射与未来轨迹等仍在。原 `pad_missing_context` 在完整回合外加 NaN 背景，但随机 camera 函数只是切片，没有为进行中飞行重新插入空历史；此外 TCN 边界使用零 padding，GRU 从新序列状态开始，首帧 `dt_prev` 固定为 0.033 秒。这些因素共同造成边缘输入差异，frame normalization 不会恢复已丢失的入射轨迹。

使用事先固定的 id-hash 抽样、CPU frame6 权重作诊断：随机组 72 例，首帧 p_hit≥0.5 有 1 例、composite≥模型阈值 0.45 有 3 例；裁切相对同一帧完整上下文的 p_hit 中位变化 +0.0399。由于同时截右端也会改变未来上下文，另作了保留父序列原右端、仅截左端的控制。随机组 17 例仅截左端的中位变化 +0.0611、最大 +0.397；再截右端的中位影响 0、最大 +0.00363。hard 提案控制组 15 例仅截左端中位 +0.0611，说明左侧上下文丢失本身足以影响模型分数。以上是分数变化和阈值超限，不能称为已解码事件 FP 或准确率。

补样规则固定为 `bfmd-native-flight-boundary-negative-v1`，实现于 `scripts/hit_boundary_training.py`：只对原生、已 padding 的 BFMD train 回合调用一次，使用独立 RNG。候选首帧及紧接两帧有原始球心，处于原首末拍之间；距最近 departure 标签 >100 ms，距下一 departure >260 ms（120 ms 前缀 +100 ms 安全距离 +40 ms 视觉/出球差异），距 bounce >220 ms；未来 100 ms 的归一化位移 >0.01，剩余源时间至少 800 ms。均匀选择一个候选起点，再独立均匀选择 800–2000 ms 长度。

候选必须通过实际 cropped macro 编码的后置检查：首个编码帧仍是裁切帧 0，清理后球仍可见，整个 120 ms 前缀清除视觉触拍包络，并且清理/插值后的前 100 ms 位移仍 >0.01。拒绝后不重抽、不重新开放任何标签或可见性。规则没有使用任何模型分数。返回记录保留原时钟、原 hits/bounces 和 source_record_id，采用已有 `visible-events-v2`；不把保留的第一拍改成新发球，live 仍按原回合定义。

最终 461 个原生回合中，9 个没有候选；452 次实际尝试接受 451 次。唯一后置拒绝是 china_shi_wang/085：原首点约 (494,167) 在 33 ms 后跳到 (682,318)，归一化速度 7.68/s，随后只有 0.143/s，现有首尾离群点规则删掉了首点。初稿采用较窄下一拍距离时的拒绝 china_shi_wang/004 同理，为 22.18/s→0.082/s；初稿不是最终选择规则。两例细节保存在 `cleanup-rejection-diagnosis.json`。这说明仅原始可见性和“有位移”不够，必须在实际清理后复核。

训练入口已增加 `--boundary-negative-views {0,1}`，默认 0。`build_dataset` 的三元返回 API、原 counts 字段含义和所有原随机数流保持；新增序列统一追加在原 BFMD/camera/全部 raw repeats 之后，只对每个 native 回合抽一次，不对其 4 个 variant 重复抽取。新增样本走普通 BFMD `encode_record`，不使用 raw teacher 辅助软目标。启用时报告全部 461 个源审计、451 个接受来源、拒绝原因、独立种子和 helper SHA。验证组、策略选择与推理代码没有改变；标签、安全距离、来源键等只用于训练选样，不进入推理特征。

验证已完成：

- 12 项 helper/集成测试，包括非法 split/时钟、确定性、原对象不变、坏首点拒绝且不重抽、原 camera RNG 不变、主入口选项/报告、原三元 API 与追加顺序。默认关闭与改动前 build_dataset 快照产生相同目标，一次真实 AdamW 更新后的测试网络权重逐张量相等。
- 使用实际 461 个原生训练回合重放，452 个候选的起止、时钟、轨迹散列及接受/拒绝结果与冻结 probe 逐条一致。451 个接受样本的前缀 hit target 全部 <1e-5、offset 权重为 0、live 为 1，serve 目标全段为 0。
- 原 camera 5 项与 Fuzhou review 16 项回归通过。
- 实际读取 5 场 BFMD train 与 15 段已打开的 raw 训练素材（含导播分段记录），分别执行旧版和启用补样版的完整编码。两轮均实际重算原 X/Y 及 CPU teacher 目标，没有复用特征缓存。原 3,957 条序列逐张量、逐位置完全一致，raw visual→departure 转换也一致；末尾新增 451 条。原 prefix 哈希为 `35924f9f75504fb26c3b12fd0f60bc212fc44f33b81210ad464c151ef99d6c78`。

本轮没有训练新权重。下一实验可在相同 raw 父模型、原数据、原种子和选择协议上，仅增加 `--boundary-negative-views 1`；不同时启用 Fuzhou review，以便区分变化原因。需继续检查真实边缘击球是否因负例增加受损，不能只观察左边缘误报。

重现命令：

```powershell
python -m scripts.probe_hit_left_boundary_training
python -m scripts.validate_hit_boundary_training --real-train
python -m scripts.audit_hit_boundary_dataset
```

默认输出均在 `data/work/hit_left_boundary_training`，不会覆盖本归档。逐样本 JSON 使用确定性 gzip 压缩保存，`integrity.json` 同时固定压缩文件、解压内容和相关源码散列。没有原始视频或整场原始坐标文件纳入归档。
