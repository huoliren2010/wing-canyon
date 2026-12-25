# LESSONS_LEARNED.md — WebGPU 实拍级 3D 引擎故障复盘与经验沉淀库

> **自生长铁律**：每次在 `Wing Canyon (风峡翼装)` 或后续同级 WebGPU 3D 项目中排查出**画面显假、着色器伪影、物理穿模、性能抖动或云端编排踩坑**后，必须调用 `scripts/record_lesson.py` 追加一条 `LL-XXX` 结构化记录，并同步至项目仓库 `docs/LESSONS_LEARNED.md`，确保任何新开窗口与多模型子 Agent 永久免疫同类缺陷。

---

## 记录模板

```markdown
### LL-XXX | YYYY-MM-DD | <简短标题>
- **影响范围**：项目 / 模块 / 着色器或脚本
- **故障现象**：实际看到的异常表现（附像素坐标或量化指标）
- **根因层**：几何烘焙 / WGSL 光照大气 / 物理生物力学 / 镜头后处理 / 云端工具链
- **为何漏审**：原有自动化门禁为何没拦住
- **治本修复**：具体数学公式、代码改动与防复发机制
- **回归验证**：对应单元测试或 1080p WebGPU 实机验收机位
- **禁止反模式**：以后严禁再犯的写法
```

---

## 历史沉淀记录（v1.0 → v4.0 全量实战结晶）

### LL-001 | 2026-12-24 | 高海拔俯瞰远平面 `Z_FAR = 16 km` 海面水平硬切线（矩形海边界）
- **影响范围**：`Wing Canyon v3.5 → v4.0` · `src/shaders/world.wgsl`（`vsSea` / `fsSea` / `fsSky`）
- **故障现象**：当飞行员爬升至海拔 `1,280–1,400 m` 俯瞰峡湾大海时（`s=2150m`），太阳下方海天交界处出现一条极其生硬的水平截断线：下方是深蓝海面，上方突变为暖橙天空。
- **根因层**：透视远裁剪面几何（Reverse-Z `Z_FAR = 16,000 m`）与天空盒衔接断层
- **为何漏审**：低海拔（`< 250 m`）视角下视线倾角平缓，海平面在被 `Z_FAR` 裁剪前已接近地平线；高海拔 `1,300 m` 下 `dir.z = -1300 / 16000 = -0.081`（地平线下 `4.6°`）即触发 `Z_FAR` 裁剪，使 `dir.z ∈ [-0.081, 0]` 区间落入 `depth == 0` 的 `fsSky` 而非 `fsSea`。
- **治本修复**：在 `world.wgsl` 提炼共享解析远海函数 `wcDistantOcean(rayDir)`（计算 `8 km..240 km` 无限 `Z=0` 海平面 Fresnel 天空反射、深水散射与指数大气消光至地平线 `sky()`）：`fsSea` 在 `smoothstep(8200.0, 13800.0, d)` 平滑过渡至 `100% wcDistantOcean`；`fsSky` 在 `F.camPos.z > 1.0 && d.z < 0.0` 时按 `smoothstep(0.0, -0.0018, d.z)` 调用同一个 `wcDistantOcean`。两边在 `14..16 km` 处数学输出 100% 恒等，海面硬边在任意海拔彻底清零。
- **回归验证**：`verify_v4_e2e.py` Shot 4（`s=2150&mode=explore&yaw=-0.38`，海拔 `1283 m`）。
- **禁止反模式**：高空飞行/开放海域场景严禁仅靠扩大有限海面网格尺寸（却受限于 `Z_FAR`）而不给 `fsSky` 补齐 `d.z < 0` 共享解析海面函数。

### LL-002 | 2026-12-24 | 远海解析 `D_ggx` 掠射高光过曝被 `toneMap` 漂白成空心橙色椭圆环（`∩` 伪影）
- **影响范围**：`Wing Canyon v4.1` · `src/shaders/world.wgsl`（`wcDistantOcean`）+ `src/shaders/post.wgsl`（`toneMap`）
- **故障现象**：太阳正下方地平线与海面上出现一个诡异的竖长空心亮橙色椭圆环（中心纯白、边缘亮橙，且在 `s=102m`、`s=620m`、`s=2150m` 高空视角下均出现在远山上方 `d.z < 0` 区域）。
- **根因层**：掠射微表面法线分布 `D_ggx` 峰值爆炸 + ACES `toneMap` 高光去饱和漂白（`pk = smoothstep(white*0.35, white, l)`）
- **为何漏审**：无头 `Lavapipe` 仅检查无 `NaN/Inf`；`D_ggx(nh=1.0, a=0.0256)` 为合法有限浮点数 `~412`，乘以暖橙色 `F.sunE = [15.4, 10.1, 5.6]` 后中心亮度达 `HDR ~180`（被 `toneMap` 漂白为纯白 `1.0`），而椭圆等高线边缘 `HDR ~4.5` 未达漂白阈值，残留高饱和亮橙色，且因 `8.4°` 掠射角在纵向被拉长 `7:1` 形成竖立空心橙环。
- **治本修复**：`wcDistantOcean` 远场太阳水波高光粗糙度展宽至 `0.38`，并对高光辐照度做软上限钳制与 `16.5 km` 远场距离消光：`min(rawGlit, vec3f(0.55, 0.48, 0.40)) * (1.0 - smoothstep(8500.0, 16500.0, tSea))`。
- **回归验证**：`verify_v4_e2e.py` Shot 2（`s=102m`）、Shot 4（`s=2150m`）、Shot 6（`s=620m`）地平线无任何橙环。
- **禁止反模式**：在无波浪法线扰动的解析无限平面上严禁直接使用低粗糙度（`< 0.25`）未钳制峰值的 `GGX` 太阳镜面高光，也严禁对含高动态日柱的纹理套非线性 `1 / (1 + rawL)` 局部压缩曲线以免切出等高线色环。

### LL-003 | 2026-12-24 | Poly Haven 日落 HDRI `RGBM=16` 烘焙太阳柱通道截断导致橙红色环与水面倒影过饱和
- **影响范围**：`Wing Canyon v4.1` · `assets/tex/sky_fjord.png` + `src/shaders/common.wgsl`（`wcSkyDecode` / `sky`）
- **故障现象**：`sky_fjord.png` 在 `az=22°, el=1°..4°` 原生烘焙日落光柱处出现 `RGB=[16.0, 7.28, 1.51]` 与 `[13.31, 3.35, 1.83]`（`R/B > 4.8`），在去雾或水面 `envR()` 镜面反射时暴露出刺眼血橙色块；同时峡谷内自动曝光放大 `expo ~2.2` 后把太阳方向高空漂白成粉白色。
- **根因层**：EXR 转 `RGBM_16` 时红绿通道先触顶饱和，且峡谷暗部测光抬高全局曝光触发天空 `toneMap` 峰值漂白
- **为何漏审**：单独看 HDRI 缩略图时低曝光下看似正常日落，只有在峡谷深处高曝光（`expo > 2.0`）叠加 ACES `white*0.35` 峰值恢复时才发生色彩断层与高空褪色。
- **治本修复**：1) 在 `wcSkyDecode` 对 `luma > 2.2` 的高亮烘焙日柱平滑去饱和至暖金白 `mix(raw, min(l, 7.5) * vec3f(1.08, 0.98, 0.86), smoothstep(2.2, 5.2, l) * 0.88)`（同时净化天空与 `envR` 海面反射）；2) 在 `sky(d)` 采用 70° 宽幅线性日冕过渡（`1.0 - smoothstep(0.22, 0.94, mu)`），将日冕外高空线性融合至低亮度高饱和北欧钴蓝瑞利散射（使 `sky * expo < white * 0.35` 永不被漂白）。
- **回归验证**：`verify_v4_e2e.py` `top_sky_blue_minus_red` 指标（Shot 4 `+0.248`、Shot 6 `+0.348`，且无对角线色带断层）。
- **禁止反模式**：使用带原生太阳的日落 HDRI 时，严禁不做高亮通道去饱和就直接送入水面低粗糙度 IBL 反射，也严禁让晴天高空蓝天的线性 HDR 亮度超过 `toneMapWhite * 0.35 / maxExposure`。

### LL-004 | 2026-12-24 | `project_su_t` 在 `s = 4550 m` 截断导致远峡湾右岸出现千米级扁平泥滩煎饼
- **影响范围**：`Wing Canyon v4.0 → v4.1` · `pipeline/bake_v3_photoreal.py`（`_eval_far_z` / `raw_terrain_v3_t`）
- **故障现象**：远景海岸网格 `far_v`（延伸至 `y = 11,600 m`）左侧是陡峭峡湾高山，右侧（`x ≈ +2600 m, y ≈ 8500 m`）却伸出一大片海拔仅 `+15..35 m` 的扁平灰白泥滩半岛。
- **根因层**：赛道中心线投影函数边界截断偏斜（Coordinate Clamping Skew）
- **为何漏审**：几何与碰撞门禁只检查 `s ∈ [0, 4150 m]` 飞行走廊净空，未检查 `y > 4550 m` 远景海岸线左右对称性。`project_su_t` 将 `s` 硬截断在 `4550 m`，而 `tx(4550) ≈ -0.25 != 0`，导致 `y = 8500 m` 处 `(y - 4550) * (+0.25)` 向东偏斜 `+990 m`，把右岸被截断的 `raw_terrain_v3_t(s=4550)` 扁平基底推出了 `|u_q| < sea_hw` 沉海掩码之外。
- **治本修复**：在 `_eval_far_z` 中当 `y_q > 3850 m` 时通过 `far_mouth = smoothstep_t(3850.0, 4480.0, y_q)` 将横向坐标平滑切换为真实峡湾口东西向对称坐标 `u_far = x_q - spine_x(4250)`，并将截断基底 `z_q` 沉入 `-20 m` 海床以下，仅允许 L4 CUDA 水力侵蚀山脉 `coastal_peaks` 从水线陡峭拔起。
- **回归验证**：`verify_v4_e2e.py` Shot 4 左右两岸均为陡峭冰川侵蚀海崖，零扁平泥滩。
- **禁止反模式**：在有限长度样条曲线（Spline）定义域外生成远景地形时，严禁直接复用在端点截断 `s` 的 `(s, u)` 法向投影坐标。

### LL-005 | 2026-12-24 | Voronoi 圆形距离场（`bd`）在天生桥底生成密集圆斑水泡 & `floor()` 层理变成人工砖墙
- **影响范围**：`Wing Canyon v3.5 → v4.1` · `src/shaders/world.wgsl`（`fsTerrain`）+ `pipeline/bake_v3_photoreal.py`
- **故障现象**：1) `v3.5` 天生桥（Kjerag Arch）底面出现大量圆滚滚的鹅卵石/水泡状斑点；2) `v4.0` 初版改用 `floor(dipUV.y)` 与 `floor(dipUV.x)` 后，右侧远岩壁又出现类似城堡砌石砖墙的规则水平/竖直网格线。
- **根因层**：程序化岩石细节函数的几何各向同性（欧氏圆距离 `length(e)`）与周期阶跃量化（`floor()`）
- **为何漏审**：远看或单测均合法，只有贴近拱桥底面仰视（`s=1770m`）或大面积侧光岩壁（`s=455m`）时人类视觉对圆斑和周期网格极其敏感。
- **治本修复**：彻底废除圆形 Voronoi `bd` 与 `floor()` 分块，改用**双层 FBM 域扭曲（Domain-Warped）脊状片麻岩褶皱与斜交节理裂隙**（`1.0 - abs(2.0 * wcVn2(...) - 1.0)` 的高次幂叠加 `warp1/warp2`），并在烘焙端为天生桥写入真实水平/缓倾断裂岩阶几何。
- **回归验证**：`verify_v4_e2e.py` Shot 1（`s=455m` 右壁）与 Shot 3（`s=1770m` 桥底）均呈自然挪威花岗片麻岩断裂纹理。
- **禁止反模式**：自然岩壁/拱桥着色器严禁使用未拉伸欧氏圆 Voronoi 细胞（会产生水泡圆斑），也严禁使用低扭曲度的 `floor(uv)` 网格切分（会产生人工砌砖感）。

### LL-006 | 2026-12-24 | 2D Canvas 叠加层画穿环圆圈导致穿透 3D 翼装机翼与山体 & 粗条纹像充气泳圈
- **影响范围**：`Wing Canyon v3.5 → v4.1` · `src/game/sky_challenges.js` + `src/shaders/world.wgsl`（`vsGate/fsGate`）+ `src/gpu/renderer.js`
- **故障现象**：`v3.5` 用 2D Canvas 在 WebGPU 画布上方绘制黄色穿环圆圈，导致远在 40 米外的光环直接画在前景运动员的翅膀、松树和山岩表面之上，瞬间破坏 3D 空间真实感；`v4.0` 初版移入 3D 后因管径 `0.52 m` 且带 24 段黄白条纹显得像充气救生圈。
- **根因层**：渲染管线深度缓冲脱离（2D Overlay 无 `depth32float` 遮挡）+ 工业造型比例失真
- **为何漏审**：2D Canvas 投影坐标数学正确，但缺乏硬件逐像素深度测试。
- **治本修复**：新增 WebGPU 硬件实例化管线 `gateOpaque` / `gateTrans`（`vsGate/fsGate`，绑定主相机 Reverse-Z `depth32float` 与运动模糊 `VEL_FORMAT`），将穿环标门缩窄为 `0.16–0.22 m` 哑光深碳钛合金翼型框架 + 4 组紧凑阳极氧化挂载舱 + 内缘极细内嵌导光灯丝，并将上升热气流绘制成半透明 3D 螺旋气流丝带；2D Canvas 仅保留带 `rockSignedDistance` 视线遮挡检测与避开人体框的极简距离小字。
- **回归验证**：`tests/sky_challenges.test.mjs`（`packGpuGates` 单测）+ `verify_v4_e2e.py` Shot 1/2/3（翅膀与松枝严密遮挡后方 3D 标门）。
- **禁止反模式**：在写实 3D 游戏中严禁在 2D Canvas/DOM 层绘制需要与主角身体、树木或地形发生前后遮挡关系的世界空间几何体（标门、光柱、轨迹环）。

### LL-007 | 2026-12-24 | 岩壁中段 40m 灰白碎石条带与悬空粘贴灰色 3D 崖壁瘤块
- **影响范围**：`Wing Canyon v3.5 → v4.1` · `pipeline/bake_v3_photoreal.py` + `src/shaders/world.wgsl`
- **故障现象**：1) `v3.5` 峡谷两侧岩壁半山腰出现一条宽约 40 米的斜向灰白色条带；2) 在 `75°` 陡壁半空中强行插入浅灰色 `cliff_3/4/5` 实例时，像棕色岩壁上长了灰白色藤壶瘤块。
- **根因层**：材质权重阈值断层（`wall_factor > 0.45` 才给 `matId=0` 花岗岩，导致 `0.18..0.45` 陡坡落入灰白 `matId=1` 碎石坡）+ 实例色相/锚点失配
- **为何漏审**：几何净空合法，纯属跨材质层色彩连续性缺陷。
- **治本修复**：1) 烘焙端将 `matId=0` 花岗岩阈值下探至 `wall_factor > 0.16`，着色器端 `cliff = smoothstep(0.22, 0.45, slope)`；2) 3D 扫描崖壁实例仅选用与主岩壁同色系的暖棕片麻岩 `cliff_0..2` 深嵌谷底碎石坡脚（深插 `9.2 m`），近景栈道/测风塔/玛尼堆严格锚定在 `|z_ground - z_pilot| < 36 m` 的真实山脊肩部与台地上，严禁在陡壁半空粘贴悬浮灰岩块。
- **回归验证**：`verify_v4_e2e.py` Shot 1 岩壁从谷底到峰顶呈连续一体暖棕花岗片麻岩。
- **禁止反模式**：严禁在连续陡峭地形表面半空粘贴无接地基座、或扫描色温与主地形不一致的孤立石块模型。

### LL-008 | 2026-12-24 | 近景松树树干呈鲜艳橘红笔直细木棍、缺乏苍劲风弯与根部暗影
- **影响范围**：`Wing Canyon v3.5 → v4.0` · `pipeline/bake_v3_photoreal.py`（`_build_nordic_tree`）+ `src/shaders/world.wgsl`
- **故障现象**：近距离掠过松林时，树干笔直如交通杆，且扫描树皮贴图在阳光下呈高饱和亮橘红色，树根直接插在草地上无接触暗影。
- **根因层**：程序树干样条弯曲度过小（`0.22`）+ 扫描松树皮反照率偏暖红未做风化压暗与根部 AO
- **为何漏审**：远景 `>150 m` 被针叶遮挡不明显，近景 `<25 m` 自由视角下暴露无遗。
- **治本修复**：树干样条加入强 S 形风弯与螺旋扭曲（`bend_scale = 1.05`）及根部板根外扩（`flare = 2.15 * exp(-t*10.5)`），树冠下延至 `0.24H`；着色器对 `kind >= 19.5` 树皮做风化深炭褐压暗（反照率上限 `0.22`）、法线裂隙 `pow(..., 1.65)` AO 与根部 `2.3 m` 接地接触暗影 `rootCollarAO`，同时增强针叶逆光金边次表面透射（`pow(dot(-V,L), 3.8)`）。
- **回归验证**：`verify_v4_e2e.py` Shot 3 近景松林苍劲自然。
- **禁止反模式**：写实自然森林严禁生成笔直圆锥管树干或未经暗部风化校准的高饱和橘黄树皮。

### LL-009 | 2026-12-24 | 粒子圆形光斑穿帮、近场体积雾发灰与翼装鞋部方块感
- **影响范围**：`Wing Canyon v2.0 → v4.0` · `fx.wgsl`、`bake_v3_photoreal.py`（`_build_alpine_boot`）、`pilot.wgsl`、`feel.js`
- **故障现象**：早期气流粒子呈半透明大圆盘贴脸闪过；`0..120 m` 体积光在背阴坡面蒙上一层灰白牛奶雾；运动员双脚像方块积木且飞行姿态僵硬。
- **根因层**：Billboard 粒子缺 FBM 撕裂边缘与近镜淡出；体积光缺少太阳方向角门控；靴子截面未收踝部跟腱与鞋底沿条；`Feel` 缺入弯转头预判。
- **治本修复**：粒子半径收紧至 `0.015–0.45 m`、`<1.8 m` 近镜淡出并加 FBM 碎雾纹理；`fx.wgsl` 近场空气仅在 `smoothstep(0.42, 0.992, mu)` 太阳前向角内激活阴影投射丁达尔光束；`_build_alpine_boot` 精细雕刻收窄踝领、跟杯、足弓内收与 Vibram 扁平沿条；`feel.js` 在严格复用 4 个快照弹簧（`look/shoulder/flex/brace`）前提下加入入弯看弯心、爬升抬头与乱流不对称翼尖/膝部微操。
- **回归验证**：`tests/sim.test.mjs` 720-tick 确定性重放零误差 + `verify_v4_e2e.py` Shot 6 微距特写。
- **禁止反模式**：严禁在 `Feel` 中新增未在 `flight_world.js` 快照序列化列表登记的状态变量（会破坏确定性回放单测）。

### LL-010 | 2026-12-24 | WGSL 非均匀控制流调用 `dpdx`/`dpdy`/`fwidth` 触发浏览器 WebGPU 管线编译失败
- **影响范围**：全部 WGSL 片段着色器（`world.wgsl`、`pilot.wgsl`、`post.wgsl`）
- **故障现象**：在 `if (dist < 75.0)` 或 `if (alpha < 0.01) { discard; }` 之后调用 `textureSample` / `dpdx` / `dpdy` / `fwidth`，在部分放宽检查的工具中侥幸过关，但在 Chrome Dawn / Tint 严格标准下直接报 `derivative called in non-uniform control flow` 导致整条渲染管线黑屏。
- **根因层**：WGSL 语言规范要求所有偏导数指令必须在完全一致的控制流（Uniform Control Flow）中执行
- **为何漏审**：早期仅做正则语法扫描，未跑 Tint / `wgpu-native` 严格管线编译审计。
- **治本修复**：将所有 `dpdx`、`dpdy`、`fwidth` 全部提升至每个 `@fragment` 入口函数最顶部（任何 `if`、`return`、`discard` 之前），再用 `textureSampleGrad` 或 `textureSampleLevel` 采样；并固化进 `scripts/validate_wgsl.py` 与 `scripts/headless_render_qa.py --strict`。
- **回归验证**：`python3 scripts/validate_wgsl.py`（6/6 WGSL OK）+ `headless_render_qa.py --strict`。
- **禁止反模式**：严禁在含 `discard` 或依赖逐像素条件分支的 `if` 块内部或之后调用 `dpdx`、`dpdy`、`fwidth` 或隐式 mip 的 `textureSample`。

### LL-011 | 2026-12-24 | Node 22 / ES2022 拒绝一元负号直接前置幂运算 `exp(-x ** 2)`
- **影响范围**：`src/track_path.js` 等共享数学模块
- **故障现象**：`exp(-((s - 1920) / 140) ** 2)` 在 Node 22 与现代浏览器 ES Module 解析阶段直接抛出 `SyntaxError: Unary operator used immediately before exponentiation expression`。
- **根因层**：ECMAScript 规范强制消除 `-a ** b` 优先级歧义
- **为何漏审**：Python 允许 `-x ** 2`，从 Python 烘焙公式手翻 JS 时极易带入。
- **治本修复**：所有高斯指数统一加显式括号 `exp(-(((s - 1920) / 140) ** 2))`，每次改 JS 必跑 `node --check` 与 `verify_pages_ready.mjs`。
- **回归验证**：`node scripts/verify_pages_ready.mjs` 全模块 AST/语法解析。
- **禁止反模式**：JavaScript 中严禁写出 `-expr ** power`，必须写成 `-(expr ** power)`。

### LL-012 | 2026-12-24 | GitHub Pages 子路径部署因绝对根路径 `/assets/...` 导致线上 404
- **影响范围**：`index.html`、`src/loader/asset_loader.js`、`assets/manifest.json`
- **故障现象**：本地 `http://127.0.0.1:8000/` 根目录测试一切正常，部署到 `https://huoliren2010.github.io/wing-canyon/` 子路径后 `/assets/manifest.json` 请求到了域名根路径 `https://huoliren2010.github.io/assets/manifest.json` 全部 404。
- **根因层**：子路径静态站点相对路径解析规则
- **为何漏审**：本地开发服务器挂载在 `/` 而非 `/wing-canyon/`。
- **治本修复**：所有 HTML/JS/JSON 资产引用一律使用无前导斜杠的相对路径 `assets/...` 或 `./src/...`，并由 `scripts/verify_pages_ready.mjs` 强制门禁拦截任何 root-slash 路径与大于 `95 MiB` / 单文件 `>18 MB` 的包体。
- **回归验证**：`node scripts/verify_pages_ready.mjs` + `tests/asset_loader.test.mjs`。
- **禁止反模式**：GitHub Pages 项目严禁出现 `fetch('/assets/...')`、`src="/src/..."` 等前导 `/` 路径。

### LL-013 | 2026-12-24 | 植物透明贴图未做 Alpha 边缘 RGB 膨胀导致远景树冠发黑边
- **影响范围**：`pipeline/bake_v2_photoreal.py` / `bake_v3_photoreal.py`（`fol_a_0..4.png`）
- **故障现象**：近看针叶颜色正常，但中远景 mipmap 降采样后整片松林边缘泛黑焦边。
- **根因层**：透明像素（`alpha == 0`）处存储了 `[0, 0, 0]` 黑色 RGB，硬件三线性 mipmap 滤波将黑底混入了半透明针叶边缘
- **为何漏审**：仅检查了 `alpha` 覆盖率（`0.28–0.45`），未检查 `alpha == 0` 像素的 RGB 非零膨胀率。
- **治本修复**：所有 cutout 植被贴图保存前必须执行多轮形态学最近邻色彩膨胀 `dilate_rgba_rgb`，并在烘焙 QA 中断言 `black_z == 0.0000`（透明区零黑底残留）。
- **回归验证**：`headless_render_qa.py --strict` 纹理审计与 Shot 1/3 远近松林无黑边。
- **禁止反模式**：任何带 Alpha 通道参与 mipmap 采样的贴图严禁在 `A=0` 区域留纯黑 `(0,0,0)` RGB。

### LL-014 | 2026-12-24 | 云端 Colab CLI 管道误跑宿主机、JSON Base64 下载包装与 WebSocket 瞬断
- **影响范围**：云端 `auto-drama-bot-vm` → Colab `hot-gpu` 远程编排链路
- **故障现象**：1) `python3 - << 'PY' | $COLAB exec` 误在跳板机而非 Colab 上执行了 Python；2) `$COLAB download` 下载的二进制 JPEG 直接打开报错（实为 JSON `{"content":"...","format":"base64"}` 包装）；3) Chrome WebGPU 连续截图后偶发 `RuntimeError: Connection was lost.`。
- **根因层**：`colab_cli` 标准输入协议与传输封装特性
- **为何漏审**：手工单次调用不易察觉，批量自动化脚本中会中断流水线。
- **治本修复**：1) 代码一律通过 `cat << 'PY' | $COLAB exec -s hot-gpu` 或 `$COLAB upload` 投递；2) 下载文件统一检查首字节 `raw[:1] == b"{"` 自动解包 JSON Base64；3) 所有 `$COLAB` 命令配 `|| $COLAB --public-api` 自动回退，超过 20 秒的烘焙/E2E 任务一律通过 `subprocess.Popen(..., start_new_session=True)` 后台守护执行并写 `/content/*.log`，配合 `schedule` 定时器非阻塞唤醒。
- **回归验证**：`v4.0` 全流程多次重烘与 6×1080p 截图回传零丢包。
- **禁止反模式**：严禁把长耗时云端烘焙直接塞进阻塞式前台 WebSocket 单次 `colab exec`，也严禁用本地 shell `sleep` 轮询代替 `schedule` 工具。

### LL-015 | 2026-12-25 | Colab T4 无头容器 Chrome WebGPU 退回 CPU SwiftShader 与 Xorg PRIME 60FPS 硬件解锁配方
- **影响范围**：Colab Ubuntu 24.04 + Tesla T4 (/usr/lib64-nvidia) · Chrome WebGPU E2E 验收链路
- **故障现象**：1) 默认 --headless=new 下 Chrome Dawn 强制绑定 SwiftShader (2 核 CPU 跑 5 万实例 <0.5 FPS)；2) Xvfb 下配置 libEGL_nvidia.so.0 作为 Vulkan ICD 因缺少 VK_KHR_xcb_surface 报 rc=-11 崩溃，直接指 libGLX_nvidia.so.0 又因无 NVIDIA GLX X11 扩展报 vkCreateInstance 失败；3) GPUAdapter.info 直接 JSON 序列化返回空对象 {}
- **根因层**：Linux 容器显示栈与 Chrome GPU 沙箱耦合：Colab 将驱动挂载在 /usr/lib64-nvidia（未入 ldconfig），且 Tesla T4 无物理显示头拒绝 NoScanout UseDisplayDevice=none；同时 GPUAdapterInfo 属性属于 WebIDL 原型 getter 而非可枚举自有属性
- **为何漏审**：先前在 12 核 L4 上跑 Xvfb Lavapipe 软光栅耗时可接受而掩盖了未命中硬件 GPU 的事实，切到 2 核 T4 后帧耗时立刻暴露
- **治本修复**：1) 将 /usr/lib64-nvidia 写入 /etc/ld.so.conf.d/nvidia-colab.conf 并执行 ldconfig；2) 安装 xserver-xorg-core + xserver-xorg-video-dummy，配置 DummyScreen + Inactive NvidiaGPU (ModulePath 指向 /usr/lib64-nvidia/xorg/modules 加载 libglxserver_nvidia.so) 拉起 Xorg :99 并导出 __NV_PRIME_RENDER_OFFLOAD=1 __GLX_VENDOR_LIBRARY_NAME=nvidia；3) 将 /etc/vulkan/icd.d/nvidia_icd.json 指向 /usr/lib64-nvidia/libGLX_nvidia.so.0（激活全部 23 项含 VK_KHR_xcb_surface 扩展）并传 --disable-gpu-sandbox；4) 显式读取 a.info.vendor / a.info.architecture 验证命中 {vendor:'nvidia', arch:'turing'}
- **回归验证**：XORG_99_CHROME_WEBGPU_ADAPTER 实测返回 {vendor:'nvidia', arch:'turing', maxTex:16384}，7 张 1080p 30 帧收敛截图总耗时 <18 秒
- **禁止反模式**：严禁在 2 核 Colab T4 容器上用 --headless=new SwiftShader 跑重度 1080p WebGPU 采样，也严禁直接 return adapter.info 而不显式解构 WebIDL getter

### LL-016 | 2026-12-25 | 双面针叶法线向相机翻转 (N = -N) 引发 2.6x 虚假塑料高光 & 6 面探针 N^2 轴向折痕
- **影响范围**：Wing Canyon v4.0 -> v5.0 · src/shaders/world.wgsl (fsTree) + src/shaders/common.wgsl (softLight)
- **故障现象**：1) 逆光仰视松林树冠背面时（s=1770m），背光松针表面泛出油亮发平的灰白塑料镜面高光；2) 近距观察 3K 碳纤头盔与翼装曲面时（s=620m），6 向环境光在法线过零轴面处存在一阶导数明暗折痕且背阴面偏暗
- **根因层**：1) fsTree 中 if (dot(N, V) < 0.0) { N = -N; } 把背向叶片法线翻向相机后送入 sunSpec()，使视线逆光时 H=normalize(V+L) 与翻转法线对齐产生虚假前表面 GGX 反射；2) softLight() 使用 max(N,0)^2 求值 6 向环境立方体（rallybench 12.7 万测试板基准实测暗面误差达 61%）
- **为何漏审**：着色器数值合法无 NaN，仅在与 Blender 4.2 OptiX Cycles 路径追踪真值及 rallybench 植被光学对比时暴露物理能量失真
- **治本修复**：1) 删除 N = -N 翻转，保持真实几何/法线贴图 N 计算正面 sunSpec（由 wSide = clamp(0.5 + 2.5*dot(N,V), 0, 1) 门控），双面漫反射与环境光按 wSide 平滑混合正反半球 E(+-S) 与 Cycles 标定金绿次表面透射，并接入 wcWiderRough 法线方差守恒粗糙度；2) softLight() 升级为 rallybench 无折痕半天球 wcAmbientCubeEval（n(n+1)/2 与 n(n-1)/2 双曲平滑过渡至 0.4*n^2，暗面误差 61% -> 27%）
- **回归验证**：Shot 3 (s=1770m 拱桥逆光松林) 与 Shot 6 (s=620m 飞行员微距) 1080p 对比验收 + Blender 4.2 OptiX Cycles 真值标定报告
- **禁止反模式**：写实双面树叶/草叶着色器严禁在计算 GGX 镜面高光前把法线翻转朝向相机 (N = -N)

### LL-017 | 2026-12-25 | 第一人称护目镜边框 |x| 尖角折点与规则网格微水雾变成灰黑胡椒噪点
- **影响范围**：Wing Canyon v5.0 · src/shaders/post.wgsl (comp) + src/shaders/pilot.wgsl (vsPilot)
- **故障现象**：初版第一人称头盔视角（cam=1）下，底部鼻梁/下巴碳纤边框中心 x=0 处出现生硬 V 字折角，且穿过瀑布水雾时护目镜两侧密集网格微水珠呈灰黑色胡椒麻点，水滴拖尾带深灰描边
- **根因层**：1) 边框 SDF 使用了含绝对值 ax = abs(pVis.x) 的一阶项，在 x=0 处一阶导数不连续；2) 微水雾对折射采样乘了 0.96 压暗系数且网格密度过高（cellScale=74），大水滴 rim 乘了 (1 - 0.34*rim) 人工黑边
- **为何漏审**：全部 5 项自动化门禁与亮度均值（mean=0.552）均合格，唯有 1920x1080 实机截图肉眼逐帧终审能抓出美学破绽
- **治本修复**：1) 护目镜开窗全部改用 x^2 = pVis.x * pVis.x 的 C-infinity 偶次光滑曲线与高斯鼻翼弧线；2) 移除水滴人工黑边，改为 IOR=1.333 球冠广角放大折射 + 1.03x 通透增益 + 天空菲涅尔与太阳焦散亮边，微水珠降频为稀疏随机晶透水珠；3) vsPilot 在 cam=1 且非对手时剔除自身 part 3/4 外壳防穿模同时保留完整阴影投射
- **回归验证**：v5_07_helmet_visor_1p_droplets.jpg (s=1005&cam=1 200m 瀑布第一人称 1080p 实机终审)
- **禁止反模式**：屏幕空间光学玻璃水珠/雾滴严禁对折射背景做变暗乘积或人工灰黑描边，护目镜中心对称轮廓严禁使用含 |x| 一次项的非光滑函数

### LL-018 | 2026-12-25 | 无头 Linux Chrome 缺 CJK 字体导致中文 HUD 豆腐块 & QA 探针读取未暴露字段静默返 -1
- **影响范围**：Colab Ubuntu 24.04 WebGPU E2E 验收环境 + verify_fast_v5.py
- **故障现象**：1) 1080p 截图顶部与左下中文 HUD 标签渲染为 □□□ 豆腐块（不影响用户 Mac/Windows 浏览器，但干扰视觉终审）；2) 验收报告中 waterfall_spray_state 返回 {fxCount: -1, lensWetness: -1}，未真正校验运行时粒子数
- **根因层**：1) Colab 基础镜像未安装 Noto Sans CJK 字体包；2) window.wingCanyon 未导出 fx 引用，而探针脚本使用 ?? -1 容错 fallback 吞掉了断言
- **为何漏审**：页面无 JS 报错、图像均值正常，若只看 JSON 返回值而不严校验 >= 0 且肉眼看截图会漏掉盲区
- **治本修复**：1) 将 fonts-noto-cjk 安装固化进可复用脚本 scripts/setup_colab_xorg_webgpu.py，每次初始化自动补齐中文字体；2) 沉淀可复用脚本 scripts/cycles_truth_calib.py 与 docs/REUSABLE_WGSL_PATTERNS.md，禁止一次性验收探针用 ?? -1 静默吞掉缺失指标，必须在断言阶段强检 > 0
- **回归验证**：python3 -m py_compile scripts/setup_colab_xorg_webgpu.py scripts/cycles_truth_calib.py && 后续 1080p 验收截图中文清晰渲染
- **禁止反模式**：严禁在 QA 探针脚本中用 ?? -1 静默放行未暴露的运行时指标，也严禁在无中文字体的 Linux 容器里长期容忍豆腐块截图
