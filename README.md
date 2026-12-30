# SpriteFlow：基于 LLM 与 ComfyUI 的游戏美术资产批处理与质检工作台

面向中小型游戏研发团队的轻量级 AIGC 美术生产管线与 Web 工作台。将策划的 CSV/YAML 批量道具与角色设定表，通过大模型/画风词典编译为标准化提示词，由 `GraphBuilder` 动态编译为 **ComfyUI 后端 `/prompt` 执行 DAG** 与 **前端可视化画布 `.json`**，调度本地或 Colab 云端 GPU Worker 批量生成，并在进引擎前自动完成废图拦截重抽、透明通道抠图去杂边、多尺寸 UI 规格裁切（立绘 / 512×512 对话半身像 / 128×128 背包图标）及 PNG 配方血缘归档。

---

## 解决的核心工程问题

| 环节 | 常见手工作坊痛点 | SpriteFlow 处理方式 |
| :--- | :--- | :--- |
| **策划设定 → 生图输入** | 策划中文设定描述与生图 Tag 体系脱节，多人手写提示词画风难统一 | `PromptCompiler` 支持接入 OpenAI 兼容大模型接口（无密钥时自动回退双语规则词库），自动注入项目质量词、LoRA 触发词并剔除冲突反向词 |
| **ComfyUI 节点图维护** | 原生节点连线对非技术美术门槛高；纯脚本拼 JSON 又没法拖回画布微调 | `GraphBuilder` 一次编译同时输出 `/prompt` 执行图与带 `nodes/links` 坐标的画布 `.json`，串联“抽卡初筛 → 1.5x 高清重绘 → 2K/4K 超分”，支持多槽位 LoRA 底模兼容预警、CLIP Skip 自动匹配、ControlNet / IP-Adapter / 蒙版重绘与 Tiled VAE 防爆显存 |
| **批量排队与断点恢复** | Colab 云端或单卡算力掉线后整批重跑，重复提交浪费 GPU 时间 | `JobStore` 基于 SQLite WAL 检查点持久化状态机，按 `spec_hash` 唯一键做幂等去重，异常中断重启自动恢复未完成任务，跨底模切换主动调 `/free` 释放显存 |
| **进引擎前质检与切图** | 批量跑图混入黑图/过曝废图，原图还需人工抠背景、按 UI 尺寸一张张切图 | `postprocess` 内置像素亮度均值/方差/动态范围检测，拦截黑图与低熵坍缩图并自动换种子重抽；自动做四角洪泛抠图 + 边缘透明度柔化去杂边，导出 `master`、`512×512` 对话像与 `128×128` 背包图标，并将配方写入 PNG `tEXt` 块支持原图一键反解复现 |

---

## 目录结构

```text
spriteflow/
├── presets/game_styles.yaml        # 项目画风预设（MMO二次元角色立绘 / 暗黑风道具图标）与 LoRA 元数据表
├── examples/mmo_assets_batch.csv   # 示例策划批量资产设定表
├── src/spriteflow/
│   ├── models.py                   # Pydantic 数据契约与确定性 spec_hash 计算
│   ├── prompt_compiler.py          # CSV/YAML 解析、LLM/词库提示词编译、LoRA 底模兼容与 CLIP Skip 校验
│   ├── graph_builder.py            # 双格式 ComfyUI DAG + 画布 JSON 动态编译器、XYZ 参数网格展开
│   ├── worker.py                   # ComfyHttpWorker（对接本地 8188 或 Colab 隧道）与离线预览 Worker
│   ├── postprocess.py              # 像素级废图质检、透明抠图去杂边、多规格切图、PNG 配方写入与反解
│   ├── store.py                    # SQLite WAL 任务队列、断点恢复与幂等去重
│   ├── pipeline.py                 # 批量编排、换种子自动重抽、HTML 质检报告与 ZIP 资产包导出
│   ├── server.py                   # FastAPI 轻量 Web 工作台与 REST 接口
│   └── cli.py                      # 命令行入口（demo / batch / inspect-png / serve）
└── tests/                          # 单元测试、废图注入重抽验证与 Web API 集成测试
```

---

## 快速上手

```bash
pip install -e ".[dev]"

# 1. 运行全量自动化测试
pytest

# 2. 离线跑通示例策划表批量生成、多规格切图、HTML 报告、ZIP 打包与 XYZ 网格对比
python -m spriteflow demo --out-dir outputs/demo_run

# 3. 对接本地或 Colab 云端隧道 ComfyUI 节点跑真实批量产线
python -m spriteflow batch --input examples/mmo_assets_batch.csv --comfy-url http://127.0.0.1:8188 --out-dir outputs/prod_batch

# 4. 从任意导出的 PNG 原图反解完整采样参数与 LoRA 配方
python -m spriteflow inspect-png outputs/demo_run/npc_frost_mage/npc_frost_mage_master.png

# 5. 启动本地 Web 工作台（默认 http://127.0.0.1:8090）
python -m spriteflow serve --port 8090
```
