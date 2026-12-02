补充数据可用性审计（2026-12-02）

找到一段公开、无需登录、有音轨并有稀疏击球标签的小样，但原始 PTS 存在重复和倒退。已保留原字节、下载范围、ZIP CRC、SHA256 和逐帧 PTS；该片暂不进入训练，也不能按平均 FPS 计算时间准确率。没有验证到新的“特写镜头 + 精确接触标签 + 已校准音轨”数据池。此审计没有运行击球网络，没有打开新 v3 的模型结果，也没有修改生产代码或冻结参考。

主要机器可读记录为 [report.json](report.json)，原始来源和下载校验见 [sample-provenance.json](sample-provenance.json)，源像素复核见 [sample-pixel-review.json](sample-pixel-review.json)，逐帧时钟见 [sample-native-clock.json](sample-native-clock.json)。这些文件以 LF 保存；[artifact-integrity.json](artifact-integrity.json) 记录 JSON 散列及本地原始元数据散列。大视频没有复制进 results。

已有 22 段开发 MP4 之外，又检查了 221 个本地媒体文件：4 段 BFMD demo 有音轨，1 段 Bangkok 旧 MP4 和 216 个 NYCU AVI 没有音轨。Petronas 已用于 Stage7C 音频开发，其余 3 段 BFMD 是历史 legacy；均不能称为新未见数据。NYCU 的片段从离拍后的飞行开始，`Event` 是兼容字段，不能把首帧变成触拍真值。完整记录见 [local-stream-audit.json](local-stream-audit.json)，旧音频使用证据是 `docs/stage7c.md` 和 `results/stage7c/audio/development.json`。

小样来自作者 [Badminton-hit-detection 官方仓库](https://github.com/kwyoke/Badminton-hit-detection) 链接的 [公开 Drive](https://drive.google.com/drive/folders/13Ja-lZCNNbWelWcb3oP4L4if8khqTfUo)。事先选择规则为 amateur singles 的 `match_china2` 组、文件名排序首段 `singles0`。通过 HTTP 206 仅取该 MP4 和 CSV 的 ZIP 条目，新增成员下载 1,607,078 字节；解压后视频 1,614,289 字节、CSV 2,748 字节，两个 ZIP CRC 均通过。公开视频只是可访问的作者研究发布，未核实到独立数据许可证，不据此承诺商业或再分发权利。

本地原件：

- 视频：`F:\Personal\Code\badminton\data\raw\hit-detection-supplement\am_singles\match_china2\rally_video\singles0.mp4`
- CSV：`F:\Personal\Code\badminton\data\raw\hit-detection-supplement\am_singles\match_china2\player_hit\singles0.mp4_player_hit.csv`
- 原始 PTS：`F:\Personal\Code\badminton\data\work\hit_supplement_sources\hit-detection-sample-native-clock.json`
- FFmpeg 解码记录：`F:\Personal\Code\badminton\data\work\hit_supplement_sources\hit-detection-sample-showinfo.log`

视频为 1280×720、282 解码帧，有 AAC 44.1 kHz 双声道音轨；音轨非静音不等于已验证拍声或音画同步。OpenCV 和 FFmpeg passthrough 均显示：帧 123/124 同为 5.00 秒，帧 247→248 从 9.96 秒倒退到 9.92 秒，此外有 0.08/0.12 秒跳步。ZIP 完整性通过，因此不能归咎于这次范围下载缺字节。原时钟应保留，修复与同步必须单独验证。

CSV 是完整 0–281 帧行表，`player_hit` 有 275 个零和 7 个孤立非零，位于 8、44、80、117、151、189、216；`rally_bound` 仅在 238 有非零。作者的 GRU 把 14 帧窗口最后 6 帧内含击球作为训练窗口目标，这不等于原 CSV 的瞬时标签已通过精确触拍复核。不能把 `rally_bound`、首尾、标注存在性或裁切可用性作为推理输入。

逐一查看标签中心 ±5 帧后，原画面支持这些回球存在；保守支持区间分别为 `[7,9]`、`[42,45]`、`[79,81]`、`[115,118]`、`[150,152]`、`[188,190]`、`[215,217]`。这是已知发布者标签后的像素审核，不能声称完全盲态发现，也不是可直接用于计分的新精确参考。近端头顶拍及末次低位回球较清楚，远端球拍小，直接接触瞬间不清。只保留源帧范围，不推定声画偏移。整片是同一低机位广角，没有特写；开头已在高球回合中，没有完整发球，结尾包含回合结束后的动作。比赛和选手身份未确认，上游预训练重合也未知。

其余正式来源比较如下；访问与语义均以官方说明及实际读取的包目录为准。

| 来源 | 标签语义 | 原视频可取回性与限制 |
|---|---|---|
| [ShuttleSet](https://github.com/wywyWang/CoachAI-Projects/blob/main/ShuttleSet/README.md) | 每拍 hitting time / frame_num | 检查的 44 场索引有 43 个 YouTube 链接、1 个空值，没有核实到官方直链 MP4 镜像。当前 Fuzhou 训练场已在其中；需按整场身份去重。 |
| [ShuttleSet22](https://github.com/wywyWang/CoachAI-Projects/tree/main/CoachAI-Challenge-IJCAI2023/ShuttleSet22) | hitting time / frame_num | 未核实官方直链视频，未下载视频。 |
| [BadmintonDB](https://github.com/kwban/badminton-db) | stroke 动作起止区间，另有 Camera/Visibility/Error | 官方列 9 场 Ginting/Momota 的 YouTube 来源，未提供已核实的直接视频文件；动作区间不是触拍瞬时。 |
| [Fine-Badminton，Beihang 2026](https://zenodo.org/records/20292976) | 动作发起至触球和紧接随挥结束，`start/end/label/location` | ZIP 6,455,837,331 字节、10 个视频成员全部 DEFLATE。只读 137,794 字节目录/README/LICENSE/一份 CSV，没有下载视频。 |
| [FineBadminton MM25](https://ilearn-lab.github.io/MM25-FineBadminton/) | 另一个逐拍/回合语义数据集 | 网站代码有 benchmark 视频路径，但本次未读取视频；[论文](https://arxiv.org/html/2508.07554v1)说明使用 TrackNetV3/VideoMAE 后人工精修，不能默认全流水线隔离。 |

Beihang 的 ZIP 可按成员范围提取，但 DEFLATE 要从成员开头解压，不能把 ZIP 任意字节段当作可随机定位的 MP4 时间段。三份较小且文件名明确的候选是 2011 世锦赛 Lin Dan/Lee Chong Wei（压缩 231,130,119 字节）、2014 China Open Lin Dan/Chou Tien Chen（393,310,256 字节）、2011 总决赛 Lee Chong Wei/Peter Gade（502,025,275 字节）。没有小回合视频成员；音轨和切镜都尚未验证。目录中的同名标签可单独取回；实际检查的 Lee/Gade CSV 有 549 个动作区间，含端点长度中位数 23 帧、范围 5–59 帧，没有精确接触字段。完整目录、CRC 和取回范围保存在 [ZIP 索引](fine-badminton-zip-index.json) 与 [元数据审计](fine-badminton-metadata-audit.json)。该数据的 Zenodo 元数据写 CC BY 4.0，包内 README/LICENSE 写 CC BY-NC 4.0，并额外限制大量再分发，已记录此差异。

下一步可先解决小样的解码顺序与音画时钟，再以像素支持区间验证音频候选；不能用它替换封存 v3 或证明整体准确率。若需要更多镜头切换数据，再按事先选定的整场身份取回一个 Fine-Badminton 成员进行流和像素审查，不能从文件名或动作标签推断音轨、特写或精确触拍可用。
