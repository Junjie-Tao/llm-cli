# llm-cli

一个用 DeepSeek API 做小工具的命令行项目：**文本问答**、**JSON 输出**，以及**按自然语言规则重命名文件**（带候选校验、dry-run、账本和撤销）。

> 当前版本是一个阶段性小结，功能仍在演进。

## 文件一览

| 文件 | 作用 |
|---|---|
| `chat.py` | 文本问答（流式）；支持预设问题、`--file`、stdin 管道、批量容错 |
| `act.py` | 让模型输出 JSON；含 `validate_plan()` 计划校验 |
| `organize.py` | 重命名工作流：扫描目录 → 问模型 → 校验 → dry-run / 执行 / 撤销 |
| `questions.txt` | 示例问题清单（给 `--file` 用） |
| `requirements.txt` | 依赖：`openai`、`python-dotenv` |
| `.env.example` | 配置模板 |

运行时生成、已在 `.gitignore` 中忽略的文件：

| 文件 | 内容 |
|---|---|
| `runs.jsonl` | 每次问答一条记录 |
| `actions.jsonl` | 改名账本（成功执行 / 成功撤销） |
| `pending_plan.json` | dry-run 保存的待执行计划 |

## 环境

- Python 3.11（本地使用 `.venv`，未入版本库）
- 依赖：`openai`、`python-dotenv`

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## 配置

复制模板并填写：

```powershell
Copy-Item .env.example .env
```

```dotenv
DEEPSEEK_API_KEY=sk-你的-key
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_MODEL=deepseek-flash
```

`.env` 已在 `.gitignore` 中，不要提交。

## 用法

### chat.py —— 文本问答

```powershell
python chat.py                        # 无参数：从 stdin 读（管道 / 重定向）
python chat.py 2                      # 第 2 个预设问题
python chat.py all                    # 依次回答所有预设问题
python chat.py "自定义的问题"
python chat.py --list                 # 只列预设问题，不调 API
python chat.py -r 1                   # 显示模型的思考过程（reasoning）
python chat.py --file questions.txt   # 每行一个问题（空行和 # 开头的行跳过）
python chat.py --file questions.txt --fail-fast   # 批量时遇首个错误停止
```

- **stdout**：只有模型正文；**stderr**：模型名、问题、分隔线等提示
- 批量默认单题失败不中断，结束打印 `成功 X / 失败 Y`；有失败时退出码 1
- 单题失败立即退出；`--fail-fast` / `-x` 让批量也在首个错误停止

### act.py —— JSON 输出

```powershell
python act.py "把这句话分类成 询问/陈述：明天会下雨吗？"
python act.py --file questions.txt
python act.py --pretty "问题"          # 缩进输出
```

- **stdout**：每行一个 JSON 对象（JSONL）
- 调用 `response_format={"type": "json_object"}`，解析失败抛 `ChatError`

### organize.py —— 重命名文件

```powershell
# 1) dry-run：生成计划、校验、打印 from → to，并保存待执行计划（不碰文件）
python organize.py --root D:\photos --rule "把图片编号补零"

# 2) 执行上一步保存的同一份计划（不再问模型；执行前按当前文件重新校验）
python organize.py --apply

# 3) 按账本撤销
python organize.py --undo 20261223-161530-ab12cd
```

流程：

```
扫描候选 → 组 prompt → act.ask_json() → act.validate_plan()
→ dry-run 打印并保存 pending_plan.json
→ --apply 读取同一份计划，重新校验后逐条执行
→ --undo 校验（to 在、from 不在）后倒序撤销
```

为什么要两步：如果 dry-run 和 apply 各自问一次模型，两次结果可能不同。
所以 **`--apply` 只执行 dry-run 保存的那份计划**；文件若在期间有变化，重新校验会拒绝。

## 安全校验

`act.validate_plan(plan, root, *, candidates)` 在动手前列出所有问题，任何一条不通过就整体拒绝：

| 检查 | 拒绝条件 |
|---|---|
| `from` 命中候选列表 | 模型编造的文件名（大小写不敏感比对，Windows 上 `A.PNG` = `a.png`） |
| 路径在 `root` 内 | `..`、绝对路径、盘符 |
| `from` 是真实文件 | 不存在 / 不是文件 |
| `to` 只能是文件名 | 含 `/` 或 `\` |
| 目标不重名 | 目标已存在；plan 内 from/to 重复 |
| 结构完整 | 顶层非对象、`action != "rename"`、`plan` 非空数组、from/to 缺失或类型不对 |

其它约定：

- 默认 **dry-run**，只有显式 `--apply` 才会改文件
- **不覆盖**已存在的文件（没有 `--force`）
- 执行中单条失败继续，最后汇总；账本只记成功的
- 撤销前整体校验，任何一条不满足整批拒绝，不会撤一半

## 日志

`runs.jsonl`（每行一个 JSON）：

```json
{"ts": "2026-12-23T16:20:00+08:00", "source": "custom", "model": "deepseek-flash",
 "base_url": "https://api.deepseek.com", "question": "...", "answer": "...",
 "status": "ok", "error": null, "elapsed_ms": 583}
```

`actions.jsonl`（每行一个 JSON）：

```json
{"ts": "...", "run_id": "20261223-162000-ab12cd", "root": "D:\\photos",
 "from": "1.png", "to": "001.png", "status": "ok", "error": null}
```

- `status`：`ok`（已改名）/ `undone`（已撤销）
- 撤销只针对该 `run_id` 下状态为 `ok` 且尚未 `undone` 的动作

## Windows / PowerShell 提示

- PowerShell 5.1 的 `Get-Content` 默认按 GBK 解码，读 UTF-8 中文文件请加 `-Encoding UTF8`
- PowerShell 5.1 的 `$OutputEncoding` 默认是 ASCII，管道里的中文会被替换成 `?`；管道前先执行
  `$OutputEncoding = [System.Text.Encoding]::UTF8`，或者直接用 `--file`
- PowerShell 不支持 `python chat.py < q.txt` 这种输入重定向（`<` 是保留符号）
- 终端里的 `python` 要指向项目的 `.venv`（激活后或用 `.\.venv\Scripts\python.exe`）

## 当前进度

- [x] `chat.py`：文本问答、批量、流式、错误分类、日志
- [x] `act.py`：JSON 输出；`validate_plan` 计划校验
- [x] `organize.py`：dry-run / 执行 / 账本 / 撤销（T1/T2/T3 验收通过）
- [ ] 真实执行层面的更多动作类型（目前只有 `rename`）
- [ ] `--force` / 覆盖语义（目前明确不支持覆盖）
