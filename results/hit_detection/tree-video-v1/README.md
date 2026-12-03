# 事件树的 MP4、API 与冻结评估入口

两份实验树模型已通过可选 `--tree-model` 接入原片检测及原生评估。必须同时提供其绑定的原轨迹模型和背景融合包，并使用 `--mode pose`。事件树使用自己的已选阈值，仍保留自动主机位分段、原片帧号、视觉接触对齐及原手腕补检。默认不启用树。

| 模型包 | 训练轮次 | 阈值 | SHA-256 |
|---|---|---|---|
| `parent.npz` | 80 | 0.7 | `e1f547b0ed23163f254ed6c1228167f771c92f3518d721e4a6bacf53d66a7d93` |
| `extension.npz` | 285 | 0.7 | `4467d76157870b02602ee10db448f539ce751d4d0003c3a4ded7470daa0e6784` |

两者均绑定原轨迹模型 `0cf71dbc974d8e6e3feb9330f9fa1583bf3dda02d49317ef796e51286d8cead0` 及背景融合包 `db043b6c0d9de6c0bbc551e9002e9089e083c7a8c9927decd8039f6cbc5f4c36`。前者文件在 `native-backend-boundary-development/boundary/rally_hit_native_boundary.npz`，后者在 `trajectory-fusion-video-v1/background.npz`。不同基座、融合权重或特征版本均拒绝加载；完整来源分数只对原自动候选计算，神经成员仍以原顺序一次性批量计算。

树修正加入原始、尚未裁剪的合并 logit，随后统一裁剪并计算分数，避免从饱和概率逆推 logit 的误差。`event_trees` 输出字段记录模型散列、两个依赖散列、训练方案与轮次、原检查点散列、选定阈值及树/节点数。`trajectory_fusion` 继续记录原融合包信息，其中的原阈值不再是启用树时的最终事件阈值。

## 使用

仓库根目录的 PowerShell 示例：

```powershell
$env:OMP_NUM_THREADS='2'
$env:MKL_NUM_THREADS='2'
python -m badminton.hit_video clip.mp4 --device cpu --mode pose --model results/hit_detection/native-backend-boundary-development/boundary/rally_hit_native_boundary.npz --fusion-model results/hit_detection/trajectory-fusion-video-v1/background.npz --tree-model results/hit_detection/tree-video-v1/extension.npz --output hits.json
```

API 对应 `predict_video(..., fusion_model_path=..., tree_model_path=..., mode="pose")`。`scripts.evaluate_hit_native` 另外要求 `--expect-tree-model-sha256`，同时保留融合与基座的预期散列；可用 `--expect-code-sha256` 绑定代码。它核验预测内树与融合包的交叉绑定，以及评估前后所有模型文件未变，失败时不发布报告。两种入口都保护模型路径不被结果覆盖，缺少融合包的树调用在像素推理前拒绝。

## 真实入口验证

冻结方案 `2fb9e2cfcb9765e9909ea9274ac73814d3387d38f22ff2843f625bc8b4340f1a`，未把接入验证用于选模型：先声明检查既有第 80 轮以及已冻结续训的 BFMD 选择结果，再运行入口。使用已校验的自动像素缓存，不重新执行 TrackNet，也不新增独立测试。

- 289 项完整回归通过，新增 12 项包含数值模型往返、错误/缺失散列、畸形图和数组、空候选、饱和前修正、原时钟及切镜、评估时模型变动和输出保护。
- 两份包的所有树数组与训练检查点精确相同；背景便携包的两个成员所有参数数组与训练时的冻结神经模型精确相同。
- 两份包分别核对 17 个完整来源的全部候选分数和零树输出，共 34 组；15 段训练来源原片的特征、门控、候选及全部基座头逐值核对。
- 共 45 次真实 API 检测：原背景 15 段、第 80 轮树 15 段、续训树 15 段。所有事件对象和重新计分均精确复现各自冻结评估，原背景没有新增树元数据且输出不变。
- 两份包各执行两次 `badminton.hit_video` CLI，共 4 份完整 JSON 与 API 相同。两次原生评估 CLI 各覆盖两段，全部 4 组预测 JSON 和评分也与 API/原评估精确一致；复制的自动像素缓存逐文件核对散列。

上述是输入输出接入证据，不代表新增准确率收益。开发性能和仍存错误分别见 [原事件树实验](../tree-event-development-v1/README.md) 与 [严格续训](../tree-event-continuation-v1/README.md)。15 段均为已使用的训练来源；生产默认及原 v3 首次报告未改，没有重新运行已开盲六片。整体 100% 目标仍未达成。

## 复现与完整性

`reproduction/` 保留实际源码快照。恢复原实验的本地缓存、来源清单和训练检查点，在未存在的工作目录运行 `verify_tree_video.py freeze`，再依次执行 `run_tree_video.py parent`、`run_tree_video.py extension`。续训验证依赖其训练和主评估正常退出。所有真实子进程的 stdout/stderr、退出码、原预测和评估报告均保存。

`integrity.json` 记录除自身外全部字节散列，较大 JSON 使用固定时间戳 gzip，并在 `compression.json` 保存解压散列与长度。数值权重使用 `allow_pickle=False` 读取；包内森林结构、特征维度、数据类型和有限值均校验。
