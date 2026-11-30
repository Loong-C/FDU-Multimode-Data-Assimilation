# Stage 7B · 原始比赛视频到整回合重建

五段预先选定的比赛视频共 2,473 帧。自动检测和相机标定可以支持单项研究；按「全部击球和全部飞行留出点都有可信预测」的要求，三个完整曼谷回合通过 **0/3**。五段共 492 个飞行留出点，仅福州短回合的 26 个得到三维预测，其像素 RMSE 为 88.07。另两段福州剪辑从发球后开始。[预注册协议](../configs/stage7/video.json) · [结构化结果](../results/stage7b/comparison.json)

## 运行条件与来源

自动命令只读取指定 MP4 和两组公开预训练权重。它从场线恢复相机，从原始 RGB 提取球心和球员，再将带来源、时间窗的候选事件与脚点送入 7A 的联合模型。保留固定阻力 0.217 m⁻¹。研究运行按源帧编号留出余 2 模 4 的球心，候选击球与终止模块也看不到这些坐标。时序神经网络看到相邻 RGB，留出检验针对独立保留的标签坐标。默认应用模式使用全部帧。[原始视频入口](../badminton/video_rally.py)

- **球心。** TrackNetV3 的八帧网络输出 512×288 原始 sigmoid 热图。背景取本段最多 31 帧的中值。以 0.5 阈值的最大连通轮廓包围框中心定位，置信分取该框峰值。保存未补全的像素、缺测标记以及完整热图。权重和模型源码均固定 SHA-256。作者公开训练划分包含职业 match4，福州样本按公布方案属于预训练侧。曼谷三段来自 TrackNetV2 的 Test/match3；无法独立审计权重发布前所有上游数据。测试回合均未用于本项目 7B 调参。[作者及许可](https://github.com/qaz812345/TrackNetV3) · [权重校验脚本](../scripts/stage7_fetch_tracknet.py)
- **相机。** 在 11 帧中值图上识别地板主色和白线，将六条横线、边线及中心线对齐标准场地并精化交点。取主点居中、方像素、零斜切和忽略畸变。平面单应的两列经逆内参变换须正交且等长，由此求焦距，随后联合优化焦距和刚性位姿。离地网柱与网沿只用于评价。逐帧用场线附近纹理识别位移和切镜，三维输出仅使用最长连续稳定视角。模拟切镜六帧全部被拒绝。[相机实现](../badminton/video_court.py) · [合成与开发验证](../results/stage7b/camera/development-check.json)
- **球员和事件。** 采用 COCO 预训练 SSDLite320 MobileNetV3 检测人体，按近远半场跟踪，两次检测之间的短时插值只用于脚点。击球候选比较约 0.16 秒内的入射和离射像素速度，并检查球员的可及范围。点距、缺测间隔及事件强度决定时间窗；速度转折只用于提议窗口。未检测到可靠影像证据时允许缺失。历史福州 2_14_17 是视觉开发片，未参与下表统计。[SSDLite 官方模型](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.detection.ssdlite320_mobilenet_v3_large.html) · [击球候选](../badminton/video_hits.py)

## 五段封存测试视频

球心在网络分辨率下距参考不超过 4 px 计定位成功，放错位置同时计一次误报与漏报。2,209 个参考可见点命中 2,115 个，精确率 97.7%，召回率 95.7%。仅按两方均可见计算的原图 RMSE 为 10.62 px。额外曼谷 1_05_02 有一处 387.58 px 的错误，整段达 17.88 px。得分 [0.5,0.8) 的 1,931 次检测有 1,882 个定位正确，两方均可见处 11.23 px；[0.8,0.95) 的 233 次均正确、2.17 px。最高分箱无样本，未以测试集成绩反推逐帧协方差。五片全部相机成功，对人工地面特征约 1.17–2.31 px、离地特征 2.23–2.98 px。利用人工触拍时刻和侧别检查 53 个参考脚点，自动输出 52 个，平面位置中位差 0.24 m、RMSE 0.39 m。[逐帧球心和置信度验收](../results/stage7b/shuttle/validation.json) · [相机检验](../results/stage7b/camera/test-scores.json)

| 视频 | 击球命中 / 误报 / 漏报，±100 ms | 自动三维覆盖 / 飞行留出点 |
|---|---:|---:|
| 福州 3_02_00 | 9 / 1 / 4 | 0 / 56 |
| 福州 3_07_05 | 2 / 4 / 3 | 26 / 26 |
| 曼谷 1_02_00 | 19 / 7 / 3 | 0 / 151 |
| 曼谷 1_03_02 | 8 / 6 / 4 | 0 / 87 |
| 曼谷 1_05_02 | 22 / 5 / 4 | 0 / 172 |

自动候选微汇总精确率 72.3%、召回率 76.9%，60 次命中的平均时间误差为 18.1 ms。福州缺少截断发球的独立时间，计分真值只含可审阅接触时刻。曼谷使用原片转折与挥拍审阅，时刻本身存在帧级误差。第三条曼谷为额外封存回合，发球及结尾均可见，末拍发生首次表面接触的时刻有歧义，记录约第 734 帧的停止位置并保留完整时轴。[额外回合参考和局限](../configs/stage7/video-extra-reference.json)

## 同一批训练帧和留出点上的单项替换

以下使用有全套人工输入的前四段，固定阻力、终止信息、帧掩码及求解预算一致。只替换事件时，原脚点只分配至匹配事件，虚警没有人为脚点。全自动行同时改用自动终止。表中 RMSE 仅适用于有预测的观测。

| 输入变化 | 有预测 / 320 | RMSE，px |
|---|---:|---:|
| 全人工辅助 | 320 | 8.00 |
| 替换球心 | 320 | 8.25 |
| 替换相机 | 320 | 8.00 |
| 替换脚点 | 320 | 7.89 |
| 替换击球事件 | 84 | 13.77 |
| 全自动 | 26 | 88.07 |

四段同时替换的实验中，随自动击球序列出错，真实的一段飞行会被截断或合并。强制位置递推随后可使整条回合耗尽 180 次求解预算。福州短回合虽对全部飞行观测发出预测，仍有一个无解段，且像素误差约 88 px。完整性与准确性都需单独验收。仅球心检测的五段 GPU 推断约 105 秒，缓存命中时无需再跑网络。各次求解的耗时及状态在逐回合 JSON 中。[五条独立 DOP853、OpenCV 和事件验收](../results/stage7b/raw-validation.json)

在三条没有可用解的单项事件替换对照中，最后一个自动候选都晚于已知人工终止，输入彼此矛盾。开盲后移除各自这一个死球后候选，再在相同的全部测试时刻评分，三个求解仍均耗尽 180 次预算，覆盖保持 0/56、0/26、0/151。末端虚警只解释了第一道失败，拍间候选仍有问题。复算命令为 `python -m scripts.stage7b_study --step end-order`。[终止顺序对照](../results/stage7b/terminal-order-sensitivity.json)

7C 保留此版视觉流程，在新的有声赛事检验声峰同期信息能否缓解错误，并预先增加三拍短窗口对照来隔离整回合失败的传播。局部预测单列，继续考核完整回合。

## 复现

```powershell
python -m pip install -r requirements-stage7.txt
python scripts/stage7_fetch_tracknet.py
python -m badminton.video_players --prepare
python -m badminton.video_rally --video path/to/rally.mp4 --output data/work/my-rally
python -m scripts.stage7b_study --step predict
python -m scripts.stage7b_study --step score
python -m scripts.validate_stage7_shuttle
```

本机使用 PyTorch 2.11.0、torchvision 0.26.0 的 CUDA 12.8 构建，CPU 也可运行。每条轨迹及观测均保存在结果中，许可限制的原始画面、热图和本地回放保存在忽略版本控制的目录。回放位于 `artifacts/stage7/pure-{rally}-sync.mp4`，每个原始时间戳都会显示状态。[回放程序](../scripts/stage7_video_replay.py)

单项替换的分母和误差可在[对比图](../results/stage7b/component-comparison.png)中同时查看。运行 `python -m scripts.stage7_video_validate b --render --isolate` 可从原片复算并生成五条回放，另对一条改名后的匿名视频禁读既有标签与结果，从空缓存再次推断。[隔离验收](../results/stage7b/raw-isolation.json)
