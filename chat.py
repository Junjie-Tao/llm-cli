"""chat.py —— 调用 AI 回答预设好的问题，并把答案流式打印到终端。

用法：
    python chat.py                    # 回答第 1 个预设问题
    python chat.py 2                  # 回答第 2 个预设问题
    python chat.py all                # 依次回答所有预设问题
    python chat.py "自定义的问题"      # 临时问一个（不进配置文件）
    python chat.py --list             # 只列出预设问题，不调用 API
    python chat.py -r 1               # 额外显示模型的思考过程（reasoning）
    python chat.py --file q.txt       # 从文件读取问题，每行一个（空行和 # 开头的行跳过）

配置来自同目录的 .env：DEEPSEEK_API_KEY / DEEPSEEK_BASE_URL / DEEPSEEK_MODEL
"""

import os
import sys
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

# ===== 预设问题：想改问什么就改这里 =====
PRESET_QUESTIONS = [
    "用三句话解释什么是大语言模型（LLM）。",
    "Python 的 list 和 tuple 有什么区别？各自适合什么场景？",
    "写一个 Python 函数判断字符串是否为回文，并给出两个例子。",
]

SYSTEM_PROMPT = "你是一个简洁、准确的助手。用中文回答，直接给结论，不要客套话。"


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

    questions = [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if not questions:
        sys.exit(f"文件里没有有效问题（空行和 # 开头的行会被跳过）：{path}")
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
                sys.stdout.write(f"\033[2m{reasoning}\033[0m")
                sys.stdout.flush()

            if delta.content:
                sys.stdout.write(delta.content)   # 给人看
                sys.stdout.flush()                # 立刻刷出来
                parts.append(delta.content)       # 给程序用

        return "".join(parts)                     # 循环结束后返回完整字符串

    except AuthenticationError:
        sys.exit("\n鉴权失败：API Key 无效或已过期，请检查 .env 里的 DEEPSEEK_API_KEY。")
    except APIConnectionError:
        sys.exit(f"\n网络异常：连不上 {client.base_url}，请检查网络或代理。")
    except RateLimitError:
        sys.exit("\n触发限流（429），请稍后再试。")
    except APIError as exc:
        sys.exit(f"\n接口返回错误：{exc}")
    except KeyboardInterrupt:
        sys.exit("\n已手动中断。")


def main() -> None:
    # Windows 下输出被重定向（管道/文件）时，强制 UTF-8，避免中文乱码
    if os.name == "nt" and not sys.stdout.isatty():
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    args = sys.argv[1:]

    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return

    if args and args[0] in ("-l", "--list"):
        for i, q in enumerate(PRESET_QUESTIONS, 1):
            print(f"{i}. {q}")
        return

    show_reasoning = False
    if "-r" in args or "--reasoning" in args:
        show_reasoning = True
        args = [a for a in args if a not in ("-r", "--reasoning")]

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

    # 决定要问哪些问题
    if file_path:
        targets = read_questions(file_path)
    elif not args:
        targets = [PRESET_QUESTIONS[0]]
    elif args[0].lower() == "all":
        targets = list(PRESET_QUESTIONS)
    elif args[0].isdigit():
        idx = int(args[0]) - 1
        if not 0 <= idx < len(PRESET_QUESTIONS):
            sys.exit(f"问题编号超范围，可选 1~{len(PRESET_QUESTIONS)}。")
        targets = [PRESET_QUESTIONS[idx]]
    else:
        targets = [" ".join(args)]

    api_key, base_url, model = load_config()
    client = OpenAI(api_key=api_key, base_url=base_url, timeout=120.0, max_retries=2)

    header = f"模型：{model}　接口：{base_url}"
    if file_path:
        header += f"\n问题来源：{file_path}（共 {len(targets)} 个）"
    print(header + "\n")

    for i, question in enumerate(targets, 1):
        if len(targets) > 1:
            print(f"──── 问题 {i}/{len(targets)} ────")
        print(f"问：{question}")
        print("答：", end="", flush=True)

        # 返回值先留着，Day 3 的 --file 和 Day 5 的 JSON 解析都要用它
        answer = ask_stream(client, model, question, show_reasoning)

        print("\n")


if __name__ == "__main__":
    main()
