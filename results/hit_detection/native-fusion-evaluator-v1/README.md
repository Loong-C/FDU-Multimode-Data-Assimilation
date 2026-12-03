# 原生评估入口的融合模型冻结与核验

`scripts.evaluate_hit_native` 现可验证 `--fusion-model` 或 `--arm-model` 的冻结权重，必须同时提供对应 `--expect-…-model-sha256`，并使用 `--mode pose`。原基座仍需独立的权重哈希；两个修正模型选项互斥。

新增检查覆盖缺失/孤立哈希、错误权重、错误模式、输出覆盖权重、预测内的模型/基座绑定不符，以及评估期间权重被修改。失败时不发布最终评分 JSON。代码来源清单补入旧手臂、时间上下文、轨迹融合及便携包实现；冻结报告另外记录 PyTorch CPU 线程数。

232 项回归通过。使用两段已有训练视频 `bangkok_1_05_02` 和 `professional_match4_2_05_07`，分别通过真实命令行运行 background 融合模型和旧 static_geometry 手臂模型。共四组完整事件对象和逐容差评分与原冻结档案精确一致。自动球心、热图、人物与姿态缓存复制后逐文件核验哈希；没有重新提取像素，也没有运行任何新独立比赛。两条 CLI 均正常退出，CPU 两线程，原始输出与进程状态保存在本目录。

首次定向测试有一个测试夹具构造错误：重复提供 `fusion_model` 字典参数；未进入该项生产逻辑。改为明确字典覆盖顺序后九项定向测试及完整 232 项通过，原始工具观察记录保存在 `preflight.json`。

## 用法

```powershell
python -m scripts.evaluate_hit_native --manifest path/to/frozen-references.json --expect-manifest-sha256 <参考哈希> --model results/hit_detection/native-backend-boundary-development/boundary/rally_hit_native_boundary.npz --expect-model-sha256 0cf71dbc974d8e6e3feb9330f9fa1583bf3dda02d49317ef796e51286d8cead0 --fusion-model results/hit_detection/trajectory-fusion-video-v1/background.npz --expect-fusion-model-sha256 db043b6c0d9de6c0bbc551e9002e9089e083c7a8c9927decd8039f6cbc5f4c36 --expect-code-sha256 <冻结代码哈希> --mode pose --device cpu --cache-root path/to/cache --output path/to/report.json
```

这是语法示例，不能把本目录的开发回放当作独立测试。封存评估仍须在第一次运行前冻结模型、阈值、解码与代码，并报告上游跟踪器是否见过视频；看过结果后不能把后续调参重跑称为新盲测。

`plan.json`、`verification.json` 及 `*-report.json` 保存本次真实调用的哈希和完整结果。复现脚本在 `reproduction/`，还原到原仓库相对位置并使用已有本地视频及像素缓存，在新的工作目录运行 `data/work/verify_native_fusion_evaluator.py`。不覆盖原结果。`integrity.json` 校验所有归档字节，不包含自身。
