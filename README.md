# BN 统计重估服务（质检线换相机后的分类器校准 + 工位分段推理）

质检线更换相机后特征分布漂移，需要用新画面特征重估分类器两层批归一化（BN）的
统计量。服务基于 **FastAPI + NumPy**，模型权重固定，只更新 BN 统计。

在此之上实现**中心—工位分段推理**：原始特征留在质检工位，工位先通过 API 领取
当前版本的前段参数与凭据，在本地跑完第一层批归一化和 ReLU，再把激活分片回传；
中心用领参时钉住的第二层统计与分类头完成后段推理。

## 网络结构与校准语义

```
特征 x (N,8) → BN1 → ReLU → BN2 → 固定线性头 (8→3) → logits
              └── 工位本地（前段）──┘   └────── 中心（后段）──────┘
```

- 权重（两层的 γ/β 与线性头）由固定随机种子生成，进程内只读，校准永不修改。
- 每层用**全部样本**计算该层**归一化前输入**的逐通道均值与**总体方差**
  （ddof=0，流式 `sum`/`sumsq` 累加，`var = E[x²] − mean²`，float64）。
- 第二层的输入 = 用**第一层新统计**做 BN1 前向 + ReLU 后的激活（第二遍重算）。
- 版本号从 1 开始；校准中推理照常返回旧版；两层新统计在 `StatsStore.commit`
  的一把锁内同时替换并升版号——只有整轮成功才生效，失败不提交任何一层。

## 分段推理与凭据语义

1. `POST /split/claim`：工位领取**当前版**的前段参数（BN1 的 mean/var/γ/β）、
   一串 32 位十六进制凭据和到期时间（默认 30s，可用 `ttl_seconds` 缩短，最小 1s）。
   凭据在服务端落盘，并**钉住领参时刻整版 `BNStats` 快照**（含第二层统计）。
2. 工位用领取的参数在本地执行 BN1 + ReLU，原始特征不出工位。
3. `POST /split/jobs/{credential}/shards`：凭同一凭据把激活**分片**回传，可多次。
   - 未知/非法凭据 → 401；凭据到期 → 401（拒接新分片）；
   - 单分片行数超过激活额度 `MAX_ACTIVATION_ROWS` → 413，要求继续切小；
   - 已接收分片写入 `STATE_DIR` 下的 `.npy`，与凭据同目录、原子替换元数据。
4. `POST /split/jobs/{credential}/result`：中心按**钉住版**的第二层统计与固定
   分类头，对全部已接收分片做分块后段推理，返回 `version`、`logits`、
   `predictions`。因前段参数与后段统计同属领参时版本，结果与该版整网
   `/infer` 逐元素一致（float64，rtol=1e-12 实测通过）。
5 **换版**：校准提交新版只影响**之后新领取**的凭据；未到期的旧凭据继续用
   钉住的旧版统计，返回旧版号与不变的 logits。
6. **重启**：凭据、作业元数据和已接收分片都在 `STATE_DIR`（compose 中为命名卷）。
   版号计数器只在内存、重启后从 1 重新开始；即使复用了版号，未到期凭据仍按
   凭据内钉住的统计计算，不与新计数器的版号混淆。
7. **到期**：到期只拒接**新分片**；已接收分片持久保留，`result` 随时可算完
   （响应带 `"expired": true`）。拒接的分片不落盘、不计数。
8. 后段推理沿用同一套激活行数额度：分片内部按 `chunk_rows=(额度−8)//3` 分块，
   峰值同时持有 3 个块（输入块 + BN2 输出块 + logits 块），由 `ActivationLedger`
   记账，峰值行数在结果和作业状态中回显。

## 内存额度模型

- 环境变量 `MAX_ACTIVATION_ROWS`：内存中同时留存的**激活行数**硬上限
  （compose 中故意设小为 64，便于演示整批放不下的场景）。
- `ActivationLedger` 对每次二维激活块（行×通道）记账，超限直接抛错；
  **计算过程中的临时激活同样占额度**（如平方缓冲 `sq = chunk*chunk`）。
- 分块行数 `chunk_rows = (额度 − 8) // 3`：第二遍峰值同时持有 3 个块
  （输入块 + BN1 输出块 + 平方临时块），第一遍 2 个块，落盘 1 个块；
  预留 8 行给固定数量的逐通道向量（均值/方差/累加器，不视为激活）。
- 放不下的整批特征：按 `chunk_rows` 分片写入会话临时目录的 `.npy`
  （`open_memmap`），之后用 `mmap` 分块读回统计，整批从不驻留内存。
  写入字节数累计为 `temp_file_bytes`，会话结束（成功/失败/中止）即清理。

## API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/health` | 健康检查 |
| GET | `/model` | 当前版号、两层统计、额度与凭据 TTL 配置 |
| POST | `/infer` | 整网推理，回包含 `version`、`logits`、`predictions`（分块前向） |
| POST | `/calibration/start` | 开启校准轮（同时只允许一轮，否则 409） |
| POST | `/calibration/{sid}/batches` | 提交一批特征（可多次） |
| POST | `/calibration/{sid}/finalize` | 结算并原子提交；`fail_after_layer1` 为演示用故障注入 |
| POST | `/calibration/{sid}/abort` | 中止并清理 |
| GET | `/calibration/{sid}` | 会话状态（含已结束会话） |
| POST | `/split/claim` | 领取前段参数 + 凭据 + 到期时间（body 可空，可带 `ttl_seconds`） |
| POST | `/split/jobs/{cred}/shards` | 回传一个前段激活分片（到期/未知凭据 401，超限 413） |
| POST | `/split/jobs/{cred}/result` | 后段推理：版号、logits、类别（到期凭据也可对已接单分片算完） |
| GET | `/split/jobs/{cred}` | 作业状态（分片数、行数、是否到期、激活峰值） |
| DELETE | `/split/jobs/{cred}` | 删除作业及其持久化分片（清理用） |

`finalize` 成功回包：`version`、`layer1/layer2` 新统计（mean/var）、
`peak_activation_rows`（激活峰值行数）、`layer1_computed_rows`
（首层实际计算行数）、`temp_file_bytes`（临时文件写入字节数）。

## 启动

```bash
docker compose up -d --build     # 额度 64 行，端口 8000，STATE_DIR 在命名卷
./scripts/demo.sh                # 校准 API 演示（场景 A + B）
./scripts/split_demo.sh          # 分段推理演示（换版 / 重启 / 凭据到期）
python3 tests/selftest.py        # 校准自测（42 项断言）
python3 tests/selftest_split.py  # 分段推理自测（55 项断言）
```

本地不起容器时的等价命令：

```bash
MAX_ACTIVATION_ROWS=64 TEMP_DIR=/tmp/bn_calib_tmp \
STATE_DIR=/tmp/bn_split_state CREDENTIAL_TTL_SECONDS=30 \
uvicorn app.main:app
# 分段演示的重启步骤默认走 `docker compose restart api`；
# 本地进程请改用随仓库提供的钩子：
RESTART_HOOK=./scripts/restart_local.sh ./scripts/split_demo.sh
```

工位端 CLI（仅用标准库 + numpy，原始特征不离开本机）：

```bash
python3 scripts/station.py claim --ttl 120          # 领取参数与凭据
python3 scripts/station.py front features.json act.json   # 本地 BN1+ReLU
python3 scripts/station.py shard act.json           # 回传一个分片（可多次）
python3 scripts/station.py result                   # 取后段版号/logits/类别
python3 scripts/station.py run features.json --shard-rows 12   # 一条龙
```

## 演示说明

### scripts/demo.sh（校准）

- **场景 A（整批激活放不下）**：额度 64 行、分块 18 行，连续上传 3 批 ×
  150 行（共 450 行 ≫ 64）。每批分片落盘后流式累加；上传间隙调 `/infer`
  可见仍返回旧版号。`finalize` 后两层统计一起生效，版号 +1。
- **场景 B（首层算完后失败）**：新一轮上传 1 批后以
  `{"fail_after_layer1": true}` 结算，在第一层统计算完、提交之前注入故障
  → HTTP 500，不提交任何一层；随后 `/model` 与 `/infer` 仍是上一版号，
  logits 与故障前完全一致；临时文件已清理，会话状态可查（`failed`）。

### scripts/split_demo.sh（分段推理）

- **场景 1（分段 == 整网）**：20 行特征切成 12+8 两个分片，工位本地前段 +
  中心后段的 logits 与同版 `/infer` 逐元素一致，predictions 相同。
- **场景 2（换版）**：先领 v1 凭据并回传分片；校准提交 v2 后，旧凭据的
  `result` 仍是 v1 版号、logits 与校准前的整网结果一致；新领取的凭据拿到
  v2 参数，其结果与 v2 整网推理一致且与 v1 输出确实不同。
- **场景 3（中心重启）**：通过重启钩子（compose 下为 `docker compose restart
  api`，本地为 `scripts/restart_local.sh`）重启进程。重启后 `/model` 版号
  计数器回到 1（复用版号），但磁盘上的 v1 凭据仍返回 v1 版号，且重启前后
  logits 逐位相同；未知凭据返回 401。
- **场景 4（凭据到期）**：领取 ttl=2s 的凭据并先交一个分片，睡过到期后
  状态显示 `expired=true`；新分片被 401 拒接且不计数，但已接收分片的
  `result` 正常返回（带 `expired=true`）。

## 实测结果（本环境实跑，非推断）

环境无 Docker 守护进程，容器未实跑；服务用与 Dockerfile/compose **完全相同
的环境变量和启动命令**以本地 uvicorn 进程验证，重启步骤经
`scripts/restart_local.sh` 实跑。

- `python3 tests/selftest.py`：**42/42 通过**（校准语义、分块统计与暴力
  NumPy 全量计算一致 rtol=1e-10、额度、临时文件清理、故障不提交）。
- `python3 tests/selftest_split.py`：**55/55 通过**，覆盖：
  - 领取契约（凭据格式、到期时间、前段参数、额度字段、TTL 边界 400）；
  - 三分片分段结果 == 同版整网前向与 `/infer`（rtol=1e-12），重复取结果幂等；
  - 超限分片 413、维度错误 400、非法/未知凭据 401、无分片取结果 409、删除后 401；
  - 换版后旧凭据钉住 v1（logits 不变）、新凭据按 v2 计算且两版输出确实不同；
  - 模拟重启（新 `StatsStore` 计数器回到 1 + 新 manager 复用同一 `STATE_DIR`）：
    未到期凭据仍按钉住统计返回 v1 且 logits 与重启前一致，分片在磁盘存活；
  - 到期：新分片 401 且不计数，已接收分片仍可算完并与钉住版前向一致；
  - 后段推理峰值 = 3 × chunk_rows（额度 50 时为 42），不超额度。
- `scripts/split_demo.sh` 本地端到端实跑 **exit 0**，四个场景的关键断言全部
  打印 True/OK；其中重启后 logits 与重启前**逐位相同**，到期新分片返回
  HTTP 401 `"credential expired ..."`，到期凭据结果正常返回。
- `scripts/demo.sh` 回归实跑 **exit 0**：校准峰值 54 行 ≤ 64、
  `layer1_computed_rows=450`、`temp_file_bytes=29184`、版号 1→2、故障轮 500
  且旧版 logits 不变，与改动前行为一致。

## 持久化布局

```
STATE_DIR/jobs/{credential}/
├── credential.json   # 凭据、版号、issued_at/expires_at、钉住的整版 BNStats
├── meta.json         # 分片数、累计行数、激活峰值（tmp 文件 + 原子替换）
└── shards/
    ├── shard_00000.npy
    └── ...           # 已接收的前段激活，失败写入会立即删除，不留半片
```

## 未完成 / 边界说明

- **本环境无 Docker 守护进程**，`docker compose up` 未实跑；Dockerfile /
  compose 已静态核对（YAML 解析、环境变量、卷与启动命令和本地实测一致），
  应用用相同配置以本地进程直接验证过。
- 内存额度只统计服务内部物化的 NumPy 激活块；请求 JSON 解析（Python
  列表）属传输层开销，不计入激活行数（与校准部分相同的明示边界）。
- 单实例设计：进程内锁保证线程安全；多副本部署需把凭据/分片移到共享存储，
  并让版号计数器持久化（当前计数器仅内存，靠凭据内钉住的统计保证语义）。
- 凭据到期后作业目录不做自动 GC（演示规模可忽略），提供
  `DELETE /split/jobs/{cred}` 显式清理；TTL 上限为默认 TTL 的 100 倍。
- 分片以明文 `.npy` 落在 STATE_DIR，演示环境无鉴权/加密；生产需加传输与
  静态加密、工位身份认证，并移除故障注入开关 `fail_after_layer1`。
- 方差用 `E[x²]−mean²` 单遍累加，float64 下对演示规模足够；极端量纲场景
  可换 Welford 两趟算法（会多一趟 IO）。
