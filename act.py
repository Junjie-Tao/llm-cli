"""act.py —— 让模型输出 JSON（结构化结果），供后续自动化步骤使用。

用法：
    python act.py "把这句话分类成 询问/陈述：明天会下雨吗？"
    python act.py --file questions.txt      # 每行一个问题
    python act.py                            # 无参数：从 stdin 读（管道 / 重定向）
    python act.py --pretty "问题"            # 缩进输出，方便人看
    python act.py -h                         # 帮助

输出：
    stdout —— 每个问题一行 JSON（JSONL，可接 jq / pandas）
    stderr —— 模型名、问题、错误、汇总等提示信息

复用 chat.py：
    load_config / make_client / ChatError / to_chat_error /
    read_questions / read_stdin_questions / log_run / force_utf8

日志：成功与失败都会追加写入 runs.jsonl（字段同 chat.py，source 固定为 "act"）。
"""

import json
import sys
import time
from datetime import datetime

from openai import APIConnectionError, APIError, AuthenticationError, RateLimitError, OpenAI

from chat import (
    ChatError,
    force_utf8,
    load_config,
    log_run,
    make_client,
    read_questions,
    read_stdin_questions,
    to_chat_error,
)

SYSTEM_PROMPT = (
    "你是一个只输出 JSON 的助手。"
    "每次回答必须是一个合法的 JSON 对象（使用双引号），"
    "不要输出 Markdown 代码块，不要输出任何解释文字。"
)


def parse_json_object(text: str) -> dict:
    """把模型返回的文本解析成 dict；兼容外层被 ``` 代码块包裹的情况。"""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()[1:]          # 去掉 ``` 或 ```json 那一行
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ChatError(f"模型没有返回合法 JSON（{exc}）。原始内容：{text[:200]!r}") from exc

    if not isinstance(data, dict):
        raise ChatError(f"模型返回的 JSON 是 {type(data).__name__}，不是对象（dict）。")
    return data


def ask_json(
    client: OpenAI,
    model: str,
    question: str,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict:
    """问一个问题，要求模型返回 JSON 对象并解析成 dict。失败抛 ChatError。"""
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": question},
    ]
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            response_format={"type": "json_object"},
        )
    except (AuthenticationError, APIConnectionError, RateLimitError, APIError) as exc:
        raise to_chat_error(exc, client.base_url) from exc
    except KeyboardInterrupt:
        sys.exit("\n已手动中断。")

    text = resp.choices[0].message.content or ""
    return parse_json_object(text)


def main() -> None:
    force_utf8(sys.stdout)
    force_utf8(sys.stderr)

    args = sys.argv[1:]

    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return

    pretty = False
    if "--pretty" in args:
        pretty = True
        args = [a for a in args if a != "--pretty"]

    file_path = None
    for flag in ("-f", "--file"):
        if flag in args:
            idx = args.index(flag)
            if idx + 1 >= len(args):
                sys.exit(f"{flag} 后面要跟文件路径，例如：python act.py {flag} questions.txt")
            file_path = args[idx + 1]
            del args[idx:idx + 2]
            break

    if file_path:
        questions = read_questions(file_path)
    elif args:
        questions = [" ".join(args)]
    elif sys.stdin.isatty():
        sys.exit('用法：python act.py "问题" 或 python act.py --file questions.txt（详见 --help）')
    else:
        questions = read_stdin_questions()

    api_key, base_url, model = load_config()
    client = make_client(api_key, base_url)

    print(f"模型：{model}　接口：{base_url}　输出：JSON", file=sys.stderr)

    batch = len(questions) > 1
    success = 0
    failures = 0

    for i, question in enumerate(questions, 1):
        if batch:
            print(f"──── 问题 {i}/{len(questions)} ────", file=sys.stderr)
        print(f"问：{question}", file=sys.stderr)

        record = {
            "ts": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source": "act",
            "model": model,
            "base_url": base_url,
            "question": question,
            "answer": None,
            "status": "ok",
            "error": None,
            "elapsed_ms": None,
        }
        started = time.perf_counter()
        try:
            data = ask_json(client, model, question)
        except ChatError as exc:
            err = str(exc).strip()
            record["status"] = "error"
            record["error"] = err
            record["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
            log_run(record)
            failures += 1
            print(f"[问题 {i}] 失败：{err}", file=sys.stderr)
            if not batch:
                sys.exit(1)
            continue

        text = json.dumps(data, ensure_ascii=False)
        record["answer"] = text
        record["elapsed_ms"] = int((time.perf_counter() - started) * 1000)
        log_run(record)
        success += 1

        # stdout 只有 JSON：默认一行一个对象；--pretty 时缩进
        sys.stdout.write(json.dumps(data, ensure_ascii=False, indent=2 if pretty else None) + "\n")
        sys.stdout.flush()

    if batch:
        print("\n──── 汇总 ────", file=sys.stderr)
        print(f"成功 {success} / 失败 {failures} / 共 {len(questions)}", file=sys.stderr)
        if failures:
            sys.exit(1)


if __name__ == "__main__":
    main()
