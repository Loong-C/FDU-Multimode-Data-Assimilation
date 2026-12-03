# 轨迹与手臂模型：MP4/API 接入

两个已选定的开发模型现可通过 `--fusion-model` 使用。219 项回归通过；15 段视频的所有输入特征、45 组 API 事件列表、30 组融合评分及两组真实 CLI 完整报告均与冻结证据精确一致。这里复用经哈希验证的自动像素观测缓存，没有重新提取 TrackNet/姿态，也没有打开新的独立测试。

## 用法

```powershell
python -m badminton.hit_video "比赛片段.mp4" --device cpu --model results/hit_detection/native-backend-boundary-development/boundary/rally_hit_native_boundary.npz --mode pose --fusion-model results/hit_detection/trajectory-fusion-video-v1/background.npz --output hits-fusion.json
```

可改用同目录的 `guarded.npz`。两个包分别固定开发选定的阈值 0.65 和 0.80、强度 1，并绑定基座 SHA-256 `0cf71dbc974d8e6e3feb9330f9fa1583bf3dda02d49317ef796e51286d8cead0`。`--mode pose` 与视觉源帧时钟是必需的；不能同时提供 `--arm-model`。原默认模型与旧手臂入口保持原行为。

包内记录轨迹、上下文、手臂特征版本、训练方案哈希、训练轮次和两成员权重。加载时检查格式、标量类型、形状、有限浮点权重和基座绑定；不匹配会在视频提取前失败。JSON 的 `trajectory_fusion` 字段提供权重哈希、基座、阈值和这些来源信息。

## 检测成绩的范围

下表是上一轮冻结开发成绩，本次接入精确复现原视频部分；没有重新训练或选择阈值。完整依据见 [四组开发实验](../guarded-event-development-v1/README.md)。数字依次为命中 / 误报 / 漏报。

| 包 | 轮次 / 阈值 | BFMD 开发 ±100 ms | BFMD 开发 ±50 ms | 15 段训练视频 ±100 ms | 15 段训练视频 ±50 ms |
| --- | --- | --- | --- | --- | --- |
| guarded | 50 / 0.80 | 1296 / 64 / 102 | 1205 / 155 / 193 | 214 / 0 / 0 | 200 / 14 / 14 |
| background | 33 / 0.65 | 1302 / 69 / 96 | 1210 / 161 / 188 | 214 / 0 / 0 | 200 / 14 / 14 |

15 段全部是训练来源，其中 213 个点参考、1 个区间参考；100% 仅适用于这批训练片的 ±100 ms 计分。BFMD 两场比赛已反复用于开发选择，使用发布方球心；不能把这些结果写作新比赛独立测试或任意 MP4 的 100%。镜头裁切压力测试仍有误漏报，详见上一轮档案。

## 接入验证

完整源时间轴上按自动主视角分段运行基座，组装上下文、轨迹和手臂特征，再对全部候选统一运行校准网络。最后逐镜头解码、视觉对齐和飞行支持的手腕补充。人工标签不进入推理。15 段的头输出、特征和门控均逐数组等于冻结实验缓存；完整事件对象包括源帧、峰帧、时间和浮点分数逐项一致。

45 组 API 包含每片的原基座和两个新包。30 组融合结果另按原参考重新计分并核对；原基座的 15 组事件列表保持不变。两次真实 `python -m badminton.hit_video` 分别覆盖 guarded 与 background，其中包含原先漏掉区间击球的片段。CLI 用 `OMP_NUM_THREADS=2`、`MKL_NUM_THREADS=2` 与实验 CPU 两线程对齐，整个 JSON 与 API 相等。不同设备或线程数不承诺浮点分数逐位相等。

`verification.json`、`*-process.json`、字节流日志和 `predictions/` 保存执行证据；`exports.json` 记录便携包与原 checkpoint 的不同文件哈希及权重数组完全相同的核验。`reference-verification.json` 保存未修改参考与封存测试文件的 LF 哈希。

初次定向测试中，新增模拟调用错误地假定 auto 设备会选 CPU；本机实际选 CUDA，因此 24 项中 1 项失败。测试改为显式 CPU，随后完整 219 项通过；没有为通过测试改变生产设备选择。`preflight.json` 保留直接工具调用观察到的错误，不虚构未捕获的字节日志。

复现脚本保存在 `reproduction/`；恢复到所记录的仓库相对位置后，使用原始本地视频、像素缓存和开发档案，在新的工作目录执行 `data/work/run_trajectory_video_v1.py regression` 及 `verify`。脚本拒绝覆盖已有产物。此档案不附带原比赛视频。
