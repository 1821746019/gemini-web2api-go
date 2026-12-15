# Task Session (`inner[49]=40`) vs Chat Session 实测与协议调研记录

> 实测日期：2026-12-14 ～ 2026-12-15  
> 实测环境：Google Gemini Web Pro / Ultra 付费登录态（Edge CDP 真实浏览器 + VPS `gemini-web2api-go` 线上对照，`bl=boq_gemini-web-uiserver_20261214.00_p0`）  
> 相关实现提交：`807ae86`、`d5203d4`、`1bd454f`、`2d25580`

## 核心结论

1. **Task Session（`inner[49]=40`）不支持调节思考档位**，服务端忽略 `thinkingLevel`（`1/4/2`），始终走固定内置轻量思考管线。
2. **思考深度定位**：Task Session 并非复用 Chat 的 Low 或 Medium，而是 Google 内部 `FEATURE_MODE_REMY (40)` 独立思考通道；按 Chat 的 Low / Medium / High 对齐，**整体思考量 ≤ `Chat Low`（远轻于 `Chat Medium` / `Chat High`）**。
3. **额度消耗差异极大**：通过 `jSf9Qc` 实测 5h 额度净扣减（`delta5h`），同题同账号下 **Task Session 仅消耗 Chat Session（含 Low）的 1/5 ～ 1/8**：
   - 14 词简单算术题：Task 扣 **1–3**，Chat Low 扣 **10**；
   - 中等难度组合数学推理题：Task 扣 **5–6**，Chat Low 扣 **27–45**，Chat Medium 扣 **33**，Chat High 扣 **47–54**。
4. **工程取舍**：
   - **Chat Session（默认模型 `gemini-4-neon` / `gemini-4-hydrogen` / `gemini-4-carbon`）**：支持 `low/medium/high` 思考调档、支持无失忆 `KDNZr` 网页分支；缺点是额度消耗高，且无 BotGuard 时 Medium/High 偶发挂起，长上下文（~700 KB）高思考轮次易触发 Google 后端半路 `inner[31]` 报错中断。
   - **Task Session（显式 `-task` 变体 `gemini-4-neon-task` / `gemini-4-hydrogen-task` / `gemini-4-carbon-task`）**：额度省 3–10 倍、响应快、无 BotGuard 不挂起；缺点是固定轻思考不可调档、且 `KDNZr` 分支会失忆（因此在分支/rewind/模式切换时改为新建会话重发历史）。

---

## 一、前端 JS 与网页 UI 逆向结论

1. **协议槽位含义**：
   - 实时抓取 5.98 MB 前端 JS bundle（`mediaIntentWasm`）确认 `inner[49] = 40`（protobuf field 50）对应 `_.jMe(Sa, a.userSelectedFeatureMode)` 中的 **`FEATURE_MODE_REMY = 40`**。
   - 请求头 `x-goog-ext-525001261-jspb`（下标 15）与 `inner[80]` 不存在针对 Task/Remy 模式的隐藏思考档位字段，仅含标准 `thinkingLevel` 枚举：
     - `0 = UNSPECIFIED`
     - `1 = STANDARD`（Low）
     - `4 = MEDIUM`（Medium）
     - `2 = EXTENDED`（High）
     - `3 = DEEP_THINK`
2. **真实网页 UI 行为**：
   - 在 Gemini Web 中切换至 `Task` 模式后，模型选择器下的 `Thinking level` 子菜单会直接隐藏（DOM 探测为空），网页端本身也不允许在 Task 模式下调节思考档位。
3. **思考链格式差异**：
   - **Chat（Low / Medium / High）**：输出带 `**加粗标题**` + 完整说明段落的思考摘要（中等推理题上通常为 1–3 个标题段、213–730 字），且经常调用服务端代码沙箱校验。
   - **Task（`inner[49]=40`）**：输出不带加粗标题的纯单行进度短句（以 `\n\n\n\n` 分隔，如 `Calculating subset remainders...`），简单题约 44–49 字，中等推理题约 139–244 字。

---

## 二、对照实测 1：14 词简单算术题（验证 Task 是否忽略 `thinkingLevel`）

- **测试方式**：同一 Pro 登录账号，通过同源 `StreamGenerate` 交替发送同一 14 词算术题，每次调用前后查 `jSf9Qc` 测 5h 额度净扣减，测完通过 `GzXR5e` 删除测试会话。

| 会话模式 | 传入 `thinkingLevel` | 耗时 | 服务端回报名 | 思考摘要长度 | 5h 额度实扣 (`delta5h`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Task** (`inner[49]=40`) | `1` (STANDARD) | 9.7s | `4 Neon` | 44 字 | **2** |
| **Task** (`inner[49]=40`) | `4` (MEDIUM) | 9.3s | `4 Neon` | 49 字 | **3** |
| **Task** (`inner[49]=40`) | `2` (EXTENDED) | 8.4s | `4 Neon` | 49 字 | **1** |
| **Chat** (`inner[49]=nil`) | `1` (STANDARD) | 7.8s | `4 Neon` | 0 字 | **10** |
| **Chat** (`inner[49]=nil`) | `4` (MEDIUM) | >30s 挂起（无 BotGuard） | — | — | — |
| **Chat** (`inner[49]=nil`) | `2` (EXTENDED) | >30s 挂起（无 BotGuard） | — | — | — |

**观察**：
- Task 模式下无论传 `1 / 4 / 2`，服务端一律回报 `4 Neon`（无 `Medium`/`High` 后缀），耗时（8.4–9.7s）、思考长度（44–49 字）与扣费（1–3）均处于同一水平，证实档位参数被服务端直接忽略。
- 简单题上 `Chat Low` 不会生成思考链（0 字），但仍固定扣 10 额度；`Task` 仍生成极简思考进度句，但只扣 1–3 额度。

---

## 三、对照实测 2：中等难度推理题（判定 Task 对应 Low 还是 Medium）

### 题目 A（组合计数，Ground Truth = `102`）
> `How many 6-digit integers (100000 to 999999) have strictly increasing digits OR strictly decreasing digits, AND are divisible by 3? Compute carefully and end with "FINAL ANSWER: <number>".`

- **测试方式**：
  - `Chat Low / Medium / High` 在真实 Edge 网页端（带原生 BotGuard，避免无 BotGuard 挂起）逐档切换发送，DOM 检测完成态后经 `hNvQHb` 取完整思考链/正文、`jSf9Qc` 测净扣费、`GzXR5e` 删会话；同时在 VPS 线上 `gemini-web2api` 做交叉验证。
  - `Task` 使用与 `gemini-4-neon-task` 完全一致的 `inner[49]=40` 载荷在同账号及 VPS 账号各测多次。

| 档位 | 来源 | 服务端回报名 | 耗时 | 思考摘要长度 & 格式 | 正文长度 | 5h 额度实扣 (`delta5h`) | 答案 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Task (`inner[49]=40`)** ×3 | Pro 测试号 & VPS 付费号 | `4 Neon` | **29.7–33.9s**（思考 ~23s） | **178–244 字**（0 标题，2–3 条单行进度短句） | 1,952–2,120 字 | **5–6** | `102` |
| **Chat Low (`think=1`)** | Pro 测试号（VPS 付费号） | `4 Neon` | **35.7s**（`28.2s`） | **391 字 / 2 标题段**（VPS: 213 字 / 1 标题段） | 3,999 字（`2,287`） | **45**（`27`） | `102` |
| **Chat Medium (`think=4`)** | Pro 测试号 | `4 Neon Medium` | 长考（>60s） | **478 字 / 2 标题段** | 3,872 字 | **33** | `102` |
| **Chat High (`think=2`)** ×2 | Pro 测试号 | `4 Neon High` | **~100–120s** | **469–730 字 / 2–3 标题段** | 4,966–5,131 字 | **47–54** | `102` |

### 题目 B（马尔可夫链期望，Ground Truth = `5`）
> `You have a fair 6-sided die. You keep rolling until the sum of all rolls so far is divisible by 5 (excluding the initial sum 0). What is the exact expected number of rolls?`

- **Task (`inner[49]=40`)**（2 次实测）：耗时 **28.5–32.6s**（思考约 22s），服务端回报 `4 Neon`，思考摘要 **139–160 字**（2 条单行进度短句），正文 1,506–1,786 字，5h 额度实扣 **5**，答案 `5/1`（正确）。

**判定依据**：
- 无论看服务端回报名（`4 Neon` vs `4 Neon Medium`）、总耗时（~30s vs 28–36s / 60–120s）、思考摘要体量（139–244 字 vs 213–391 字 / 478–730 字）还是额度开销（5–6 vs 27–54），**Task Session 的思考强度都 ≤ `Chat Low`，明显不是 `Medium`**。

---

## 四、线上稳定性补充观察（长上下文半路 `inner[31]` 报错）

在排查一次 ~746 KB 上下文的长会话流式中断时（`gemini-4-neon` Chat Session `4 Neon High`）：
- 模型在长考并流式输出 1,595 字后，Google 后端半路出错，发送 `inner[31]=true` 并将该轮原会话记录覆写为 `"I seem to be encountering an error. Can I try something else for you?"`（经 `hNvQHb` 直接核实）。
- 复查线上同期全部 5 次 `inner[31]` 失败记录，**5/5 全部发生在 688–746 KB 上下文的 `gemini-4-neon` Chat Session（`4 Neon High`）**。
- `gemini-web2api-go` 侧 `failureReplyInLine` 正确拦下了 Google 的报错文案并在已吐字时不重复重试，且 `1bd454f` 保住了上一轮已提交锚点供后续干净分支。

---

## 五、项目落地设计

基于上述实测结果，项目最终采用如下架构（见 `internal/app/gemini.go`、`internal/app/conversation.go`、`internal/app/gemini_api.go`、`internal/app/usage.go`）：

1. **按模型名显式区分会话模式，移除全局 `session_mode`**：
   - 普通模型（`gemini-4-neon` / `gemini-4-hydrogen` / `gemini-4-carbon`）一律走纯 Chat Session，保留 `low/medium/high` 思考调档和无失忆 `KDNZr` 网页分支。
   - 显式暴露 `-task` 变体（`gemini-4-neon-task` / `gemini-4-hydrogen-task` / `gemini-4-carbon-task`），标记 `ModelConfig.TaskSession = true`，仅对该类模型设置 `inner[49]=40`（及 mode 8 槽位）。
2. **思考档位与协议声明**：
   - `supportsThinkingTiers(mc)` 对 `TaskSession == true` 返回 `false`，对客户端传入的 `reasoning_effort` / `thinking` / `thinkingConfig` 静默忽略而不报错。
   - `/v1beta/models` 仍输出 `"thinking": true`，并在模型 `description` 中注明固定内置思考、忽略调档参数、分支/rewind 时重建会话。
3. **Token 统计倍率区分**：
   - 因为 Chat 与 Task 思考摘要压缩比差异明显，区分 `thoughts_token_multiplier`（Chat 默认 3x）与 `task_thoughts_token_multiplier`（Task 默认 10x）进行用量估算。
4. **日常选型建议**：
   - 高频 Agent 工具调用循环优先选 `gemini-4-neon-task`（省额度、快、稳定性高）。
   - 需要 Medium/High 深度思考或无失忆多分支时切换 `gemini-4-neon`。
