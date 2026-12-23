"""chat.py —— 调用 AI 回答预设好的问题，并把答案流式打印到终端。

用法：
    python chat.py                    # 无参数：从标准输入读问题（管道 / 重定向）
    python chat.py 2                  # 回答第 2 个预设问题
    python chat.py all                # 依次回答所有预设问题
    python chat.py "自定义的问题"      # 临时问一个（不进配置文件）
    python chat.py --list             # 只列出预设问题，不调用 API
    python chat.py -r 1               # 额外显示模型的思考过程（reasoning）
    python chat.py --file q.txt       # 从文件读取问题，每行一个（空行和 # 开头的行跳过）
    python chat.py --fail-fast --file q.txt   # 批量时遇到首个错误立即停止

批量与错误：
    一次处理多个问题时，单题失败不中断整批：该题错误仍写入 runs.jsonl，最后在 stderr 打印
    「成功 X / 失败 Y」汇总，只展开首个错误（其余见日志）。加 --fail-fast（或 -x）则遇到
    第一个错误就停。单条问答始终立即退出。有失败时进程退出码为 1。

标准输入示例（Windows）：
    PowerShell:  Get-Content -Encoding UTF8 q.txt | python chat.py
    cmd:         type q.txt | python chat.py
    Git Bash:    cat q.txt | python chat.py

注意：PowerShell 的 Get-Content 默认按 GBK 解码，读无 BOM 的 UTF-8 文件会乱码，
     中文文件务必加 -Encoding UTF8；PowerShell 也不支持 "< q.txt" 这种输入重定向。

     另外 PowerShell 5.1 的 $OutputEncoding 默认是 ASCII，管道里中文会被替换成 "?"，
     管道前先执行：$OutputEncoding = [System.Text.Encoding]::UTF8
     最省事的是直接用 --file 读文件，完全不经过 PowerShell 的编码环节。

输出约定（可直接接管道 / 重定向）：
    stdout —— 只有模型的正文回答，干净数据，下游不需要清洗
    stderr —— 模型名、接口、问题、分隔线、思考过程等提示信息
    例：python chat.py --file q.txt > answers.txt    # 文件里只有回答

运行日志：
    每个问题一行，追加写入同目录的 runs.jsonl（UTF-8 / 每行一个 JSON 对象）
    字段：ts / source / model / base_url / question / answer / status / error / elapsed_ms
    写入前会校验记录结构（字段齐全、类型正确）；校验不通过或写文件失败只在 stderr 报警告，不会中断问答

配置来自同目录的 .env：DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL
"""

import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

BASE_DIR = Path(__file__).resolve().parent
LOG_PATH = BASE_DIR / "runs.jsonl"   # 每个问题一行，供后续分析（Day 5）

# ===== 预设问题：想改问什么就改这里 =====
PRESET_QUESTIONS = [
    "用三句话解释什么是大语言模型（LLM）。",
    "Python 的 list 和 tuple 有什么区别？各自适合什么场景？",
    "写一个 Python 函数判断字符串是否为回文，并给出两个例子。",
]

SYSTEM_PROMPT = "你是一个简洁、准确的助手。用中文回答，直接给结论，不要客套话。"


class ChatError(Exception):
    """单个问题调用失败（鉴权 / 网络 / 限流 / 接口错误）。"""


def to_chat_error(exc: Exception, base_url: str) -> ChatError:
    """把 openai SDK 的异常翻译成面向用户的中文 ChatError。"""
    if isinstance(exc, AuthenticationError):
        return ChatError("鉴权失败：API Key 无效或已过期，请检查 .env 里的 DEEPSEEK_API_KEY。")
    if isinstance(exc, APIConnectionError):
        return ChatError(f"网络异常：连不上 {base_url}，请检查网络或代理。")
    if isinstance(exc, RateLimitError):
        return ChatError("触发限流（429），请稍后再试。")
    if isinstance(exc, APIError):
        return ChatError(f"接口返回错误：{exc}")
    return ChatError(str(exc))


def make_client(api_key: str, base_url: str) -> OpenAI:
    """创建 OpenAI 客户端（统一的超时与重试设置）。"""
    return OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=2)


def load_config() -> tuple[str, str, str]:
    """读取 .env 并返回 (api_key, base_url, model)。缺配置直接退出并给提示。"""
    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        sys.exit(f"找不到配置文件：{env_path}\n请先复制 .env.example 为 .env 并填写 API Key。")

    load_dotenv(dotenv_path=env_path)

    api_key = (os.getenv("DEEPSEEK_API_KEY") or "").strip()
    if not api_key or api_key.startswith("sk-your"):
        sys.exit("DEEPSEEK_API_KEY 未配置或仍是占位符，请检查 .env。")

    base_url = (os.getenv("DEEPSEEK_BASE_URL") or "https://api.deepseek.com").strip()
    model = (os.getenv("DEEPSEEK_MODEL") or "deepseek-flash").strip()
    return api_key, base_url, model


def parse_questions(text: str) -> list[str]:
    """把整段文本解析成问题列表：每行一个，空行和 # 开头的行跳过。"""
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


def read_questions(file_arg: str) -> list[str]:
    """从文本文件读取问题：每行一个，空行和 # 开头的行跳过。"""
    path = Path(file_arg).expanduser()
    if not path.is_absolute():
        path = (Path.cwd() / path).resolve()   # 相对路径按"你敲命令时所在的目录"算

    if not path.exists():
        sys.exit(f"找不到问题文件：{path}")
    if not path.is_file():
        sys.exit(f"这不是一个文件：{path}")

    text = None
    for enc in ("utf-8-sig", "gbk"):           # 兼容带 BOM 的 UTF-8 和 Windows 常见 GBK
        try:
            text = path.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        sys.exit(f"无法识别文件编码（试过 UTF-8 / GBK）：{path}")

    questions = parse_questions(text)
    if not questions:
        sys.exit(f"文件里没有有效问题（空行和 # 开头的行会被跳过）：{path}")
    return questions


def read_stdin_questions() -> list[str]:
    """从标准输入读取问题（管道或重定向）。按字节读，再试 UTF-8 / GBK 解码。"""
    raw = sys.stdin.buffer.read()
    text = None
    for enc in ("utf-8-sig", "gbk"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        sys.exit("无法识别标准输入的编码（试过 UTF-8 / GBK）。")

    questions = parse_questions(text)
    if not questions:
        sys.exit("标准输入里没有有效问题（空行和 # 开头的行会被跳过）。")
    return questions


def ask_stream(client: OpenAI, model: str, question: str, show_reasoning: bool) -> str:
    """发一个问题，边收边打印，并返回完整回答字符串。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]

    parts: list[str] = []  # 收集碎片，最后拼成完整回答交给调用方

    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            stream=True,
        )
        for chunk in stream:
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta

            # 推理模型的思考过程（deepseek-flash 会返回 reasoning_content）
            reasoning = getattr(delta, "reasoning_content", None)
            if show_reasoning and reasoning:
                sys.stderr.write(f"\033[2m{reasoning}\033[0m")   # 思考过程属于提示，不进 stdout
                sys.stderr.flush()

            if delta.content:
                sys.stdout.write(delta.content)   # 给人看
                sys.stdout.flush()                # 立刻刷出来
                parts.append(delta.content)       # 给程序用

        return "".join(parts)                     # 循环结束后返回完整字符串

    except (AuthenticationError, APIConnectionError, RateLimitError, APIError) as exc:
        raise to_chat_error(exc, client.base_url) from exc
    except KeyboardInterrupt:
        # 用户中断不是"某题失败"，不能进批量容错逻辑，直接退出
        sys.exit("\n已手动中断。")


# runs.jsonl 记录的字段 → 允许的类型
RECORD_TYPES = {
    "ts": (str,),
    "source": (str,),
    "model": (str,),
    "base_url": (str,),
    "question": (str,),
    "answer": (str, type(None)),
    "status": (str,),
    "error": (str, type(None)),
    "elapsed_ms": (int, type(None)),
}


def validate_record(record) -> None:
    """校验一条 runs.jsonl 记录的结构；不合法时抛 ValueError（中文原因）。"""
    if not isinstance(record, dict):
        raise ValueError("记录必须是 JSON 对象（dict）")

    problems: list[str] = []
    for name, allowed in RECORD_TYPES.items():
        if name not in record:
            problems.append(f"缺少字段 {name}")
            continue
        value = record[name]
        ok = isinstance(value, allowed)
        if name == "elapsed_ms" and isinstance(value, bool):   # bool 是 int 的子类，不算合法
            ok = False
        if not ok:
            problems.append(f"字段 {name} 类型不对：{type(value).__name__}")

    if isinstance(record.get("status"), str) and record["status"] not in ("ok", "error"):
        problems.append(f"status 只能是 ok / error：{record['status']!r}")

    elapsed = record.get("elapsed_ms")
    if isinstance(elapsed, int) and not isinstance(elapsed, bool) and elapsed < 0:
        problems.append("elapsed_ms 不能是负数")

    ts = record.get("ts")
    if isinstance(ts, str):
        try:
            datetime.fromisoformat(ts)
        except ValueError:
            problems.append(f"ts 不是合法的 ISO 时间：{ts!r}")

    if problems:
        raise ValueError("记录结构不合法：" + "；".join(problems))


def log_run(record: dict) -> bool:
    """校验并追加一条记录到 runs.jsonl（每行一个 JSON）。

    结构不合法或写入失败都只在 stderr 报警告，不中断主流程；返回是否写入成功。
    """
    try:
        validate_record(record)
    except ValueError as exc:
        print(f"警告：{exc}，本条未写入。", file=sys.stderr)
        return False

    try:
        with LOG_PATH.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError as exc:
        print(f"警告：日志写入失败（{exc}），本次继续执行。", file=sys.stderr)
        return False
    return True


def make_record(source: str, model: str, base_url: str, question: str) -> dict:
    """构造一条 runs.jsonl 记录（答案与耗时留空，由 run_question 填）。"""
    return {
        "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source": source,
        "model": model,
        "base_url": base_url,
        "question": question,
        "answer": None,
        "status": "ok",
        "error": None,
        "elapsed_ms": None,
    }


def run_question(
    question: str,
    *,
    source: str,
    model: str,
    base_url: str,
    call,
    answer_to_text=None,
) -> tuple[dict, object | None]:
    """跑一道题：计时、捕获 ChatError、写 runs.jsonl。

    call           无参可调用对象，返回本次答案（成功时）；失败时抛 ChatError。
    answer_to_text 把返回值转成写入日志的文本；不传则原样记录。
    返回 (record, payload)；失败时 payload 为 None、record["status"] == "error"。
    """
    record = make_record(source, model, base_url, question)
    started = time.perf_counter()
    try:
        payload = call()
    except ChatError as exc:
        record["status"] = "error"
        record["error"] = str(exc).strip()
        record["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
        log_run(record)
        return record, None

    record["answer"] = answer_to_text(payload) if answer_to_text else payload
    record["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
    log_run(record)
    return record, payload


def force_utf8(stream) -> None:
    """Windows 下被重定向（管道/文件）时，把输出流切成 UTF-8，避免中文乱码。"""
    if os.name == "nt" and not stream.isatty():
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:
            pass


def main() -> None:
    # stdout 可能被管道接走，stderr 可能被重定向到日志，两者分别处理
    force_utf8(sys.stdout)
    force_utf8(sys.stderr)

    args = sys.argv[1:]

    # 先剥离 -r / -f 这类开关参数，再判断 --help / --list
    # 否则 "python chat.py -r --list" 里 --list 不在 args[0]，会被当成问题发给模型
    show_reasoning = False
    if "-r" in args or "--reasoning" in args:
        show_reasoning = True
        args = [a for a in args if a not in ("-r", "--reasoning")]

    fail_fast = False
    if "--fail-fast" in args or "-x" in args:
        fail_fast = True
        args = [a for a in args if a not in ("--fail-fast", "-x")]

    # --file / -f：从文件读取问题（每行一个）
    file_path = None
    for flag in ("-f", "--file"):
        if flag in args:
            idx = args.index(flag)
            if idx + 1 >= len(args):
                sys.exit(f"{flag} 后面要跟文件路径，例如：python chat.py {flag} questions.txt")
            file_path = args[idx + 1]
            del args[idx:idx + 2]
            break

    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return

    if args and args[0] in ("-l", "--list"):
        for i, q in enumerate(PRESET_QUESTIONS, 1):
            print(f"{i}. {q}")
        return

    # 决定要问哪些问题
    source_desc = None
    source_kind = "preset"
    if file_path:
        targets = read_questions(file_path)
        source_desc = file_path
        source_kind = "file"
    elif not args:
        if sys.stdin.isatty():
            # 终端里直接运行：stdin 连着键盘，直接读会静默卡住，回退到预设问题
            print("提示：未检测到管道输入，使用第 1 个预设问题。", file=sys.stderr)
            print("      从输入读问题：Get-Content -Encoding UTF8 q.txt | python chat.py", file=sys.stderr)
            targets = [PRESET_QUESTIONS[0]]
        else:
            targets = read_stdin_questions()
            source_desc = "标准输入"
            source_kind = "stdin"
    elif args[0].lower() == "all":
        targets = list(PRESET_QUESTIONS)
    elif args[0].isdigit():
        idx = int(args[0]) - 1
        if not 0 <= idx < len(PRESET_QUESTIONS):
            sys.exit(f"问题编号超范围，可选 1~{len(PRESET_QUESTIONS)}。")
        targets = [PRESET_QUESTIONS[idx]]
    else:
        targets = [" ".join(args)]
        source_kind = "custom"

    api_key, base_url, model = load_config()
    client = make_client(api_key, base_url)

    header = f"模型：{model}　接口：{base_url}"
    if source_desc:
        header += f"\n问题来源：{source_desc}（共 {len(targets)} 个）"
    print(header + "\n", file=sys.stderr)

    batch = len(targets) > 1
    success = 0
    failures: list[tuple[int, str]] = []      # (问题序号, 错误文本)

    for i, question in enumerate(targets, 1):
        if batch:
            print(f"──── 问题 {i}/{len(targets)} ────", file=sys.stderr)
        print(f"问：{question}", file=sys.stderr)
        print("答：", end="", file=sys.stderr, flush=True)

        # 返回值先留着，Day 5 的 JSON 解析要用它
        record, _ = run_question(
            question,
            source=source_kind,
            model=model,
            base_url=base_url,
            call=lambda q=question: ask_stream(client, model, q, show_reasoning),
        )

        if record["status"] == "error":
            err = record["error"]
            failures.append((i, err))
            print(f"\n[问题 {i}] 失败：{err}", file=sys.stderr)

            if not batch:
                sys.exit(1)                  # 单条问答：fail-fast（保持原行为）
            if fail_fast:
                break                        # 批量 + --fail-fast：就停在这里
            print(file=sys.stderr)
            continue                         # 批量默认：记下错误，继续下一题

        success += 1

        # stdout 只写正文：每段回答以换行结束，多段之间自然分隔
        sys.stdout.write("\n")
        sys.stdout.flush()
        print(file=sys.stderr)   # 终端里空一行（只影响 stderr）

    if batch:
        processed = success + len(failures)
        print("\n──── 汇总 ────", file=sys.stderr)
        print(f"成功 {success} / 失败 {len(failures)} / 共 {len(targets)}", file=sys.stderr)
        if processed < len(targets):
            print(f"（已提前停止，剩余 {len(targets) - processed} 题未执行）", file=sys.stderr)
        if failures:
            print("失败题目：" + "、".join(str(i) for i, _ in failures), file=sys.stderr)
            print(f"首个错误：{failures[0][1]}", file=sys.stderr)
            if len(failures) > 1:
                print(f"其余 {len(failures) - 1} 条错误见 {LOG_PATH.name}（status=error）", file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
