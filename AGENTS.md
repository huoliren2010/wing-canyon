# AGENTS.md — Wing Canyon (`风峡翼装`) 实拍级 WebGPU 引擎规范与自生长记忆工程

> **核心目标**：保持 `Wing Canyon` 始终处于对标参考站 `low-sun` 的实拍级 GoPro 视觉品质，并让每一次跨窗口、跨模型（Claude / Gemini / Codex）迭代的架构演进与踩坑经验**永久沉淀、持续生长**，绝不因切换对话窗口而失忆或复犯旧错。

---

## 1. 开工前必读记忆索引（强制规则）

任何窗口或子 Agent 接手本仓库任务前，**必须先按需读取以下三份工程记忆文档**：

1. [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — `v4.0` 六层扫描摄影测量渲染管线、`2048 B` `Frame` / Reverse-Z 冻结契约、L4 CUDA 水力侵蚀烘焙流水线、真 3D 硬件深度遮挡标门与模块权属地图。
2. [`docs/LESSONS_LEARNED.md`](docs/LESSONS_LEARNED.md) — `LL-001 ~ LL-014+` 历史视觉伪影与工程故障复盘库（高空 `Z_FAR` 海平线硬边、`D_ggx` 掠射空心橙环、HDRI `RGBM` 日柱色环、截断坐标泥滩煎饼、天生桥 Voronoi 圆斑、`floor()` 砌砖网格、2D Canvas 穿透翅膀、WGSL 非均匀偏导数等）。
3. [`docs/LOW_SUN_BENCHMARK.md`](docs/LOW_SUN_BENCHMARK.md) — 参考站 `low-sun` 五层实拍级技术底座拆解手册（用于评估真实感差距与孵化新项目）。
4. [`docs/RALLYBENCH_BENCHMARK.md`](docs/RALLYBENCH_BENCHMARK.md) — 参考基准 2 `rallybench / Trollvei 84`（Blender Cycles 离线路径追踪真值拟合、双层舱体/护目镜运动模糊解耦、24 波瓣实时环境光传输、49.4 万全几何植被 5 级 LOD/Impostor 与无状态闭合解析粒子系统）。

---

## 2. 云端开发与零本地负载铁律

- **本地只做预览，严禁本地跑重任务**：用户本地 Mac 仅用于浏览器试玩预览（`https://huoliren2010.github.io/wing-canyon/`）与查看对比报告；所有 PyTorch/CUDA 烘焙、Node 自动化测试、无头 Vulkan 校验及 `1920×1080` Xvfb Chrome WebGPU 实机截图均必须在云端 Colab GPU（`L4 / A100 / G4`）或云端 CPU 实例上完成。
- **凭据严禁入库**：任何 GitHub Token、API Key、OAuth 密钥严禁写入代码、文档、注释或测试（`scripts/verify_pages_ready.mjs` 会执行静态密钥扫描拦截）。
- **冻结契约保护**：未经同步更新 `tests/contract_audit.mjs` 并跑通全量门禁，严禁擅自改动 `src/contracts.js`（`FRAME_FLOATS = 512`、`VEL_TAG`、`@group(0)` 0..10 绑定槽位）、`src/track_path.js` 或 `Feel` 的 4 个快照弹簧字段（`look, shoulder, flex, brace`）。
- **静态包体红线**：`assets/` 总大小必须 `< 95 MiB`（`99,614,720 B`），单文件 `< 18 MB`，所有资源路径一律使用相对路径 `assets/...`（严禁前导 `/` 破坏 GitHub Pages `/wing-canyon/` 子路径）。

---

## 3. 上线前五项自动化门禁 + 实机 1080p 逐帧终审

每次推送 `origin/main` 前，必须在云端零错误、零警告通过全部 5 项门禁，并在云端 L4 采集 `1920×1080` Chrome WebGPU 画面逐帧目视核验（严禁盲推未检视的着色器或资产）：

```bash
python3 scripts/validate_wgsl.py
python3 scripts/headless_render_qa.py --strict
node --test tests/*.test.mjs
AUDIT_NO_GIT=1 AUDIT_STRICT=1 node --test tests/contract_audit.mjs
node scripts/verify_pages_ready.mjs
```

---

## 4. 记忆自生长闭环（架构改动与故障复盘强制同步）

1. **架构与模块演进必同步**：凡新增/修改渲染管线、着色器通道、烘焙阶段、操控模式或 URL 调试参数，必须在同一提交内同步更新 `docs/ARCHITECTURE.md`（若从主控机发起，同时同步本机全局技能 `~/.agents/skills/webgpu-cinema-engine/references/wing_canyon_v4_architecture.md`）。
2. **踩坑与画质修复必沉淀 `LL-XXX`**：每次修复视觉显假、渲染伪影、物理异常或工具链陷阱后，**无需用户提醒**，必须立即运行 `scripts/record_lesson.py` 追加结构化复盘至 `docs/LESSONS_LEARNED.md`（并镜像同步至本机 `~/.agents/skills/webgpu-cinema-engine/references/lessons_learned.md`）：
   ```bash
   python3 scripts/record_lesson.py \
     --title "<简短标题>" \
     --scope "<模块/着色器>" \
     --symptom "<现象与量化指标>" \
     --root-cause "<数学/着色器/烘焙根因>" \
     --qa-miss "<原门禁为何漏审>" \
     --fix "<治本修复与防复发机制>" \
     --regression "<单测或 1080p 验收机位>" \
     --anti-pattern "<严禁复犯的写法>"
   ```
