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
from pathlib import Path

from openai import APIConnectionError, APIError, AuthenticationError, RateLimitError, OpenAI

from chat import (
    ChatError,
    force_utf8,
    load_config,
    make_client,
    read_questions,
    read_stdin_questions,
    run_question,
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


SUPPORTED_ACTIONS = {"rename"}


def list_candidates(root: Path) -> list[str]:
    """程序在提问前生成的候选文件名列表：root 下的一级文件（按名字排序）。"""
    root = Path(root).resolve()
    return sorted(p.name for p in root.iterdir() if p.is_file())


def validate_plan(plan, root, *, candidates=None) -> list[tuple[str, str]]:
    """校验模型生成的 rename 计划（不信任模型）。

    plan        模型返回的 JSON 对象：
                {"action": "rename", "reason": "...", "plan": [{"from": "...", "to": "..."}]}
    root        允许操作的目录；所有路径都必须落在它里面
    candidates  程序生成的候选文件名集合；不传则取 root 下的一级文件名

    通过返回 [(from, to), ...]；不通过抛 ValueError（中文原因）。
    只校验，不执行任何文件操作。目标已存在一律拒绝（目前不支持覆盖）。
    """
    root = Path(root).resolve()
    candidates = set(candidates) if candidates is not None else set(list_candidates(root))
    cand_map = {c.casefold(): c for c in candidates}   # Windows 文件系统大小写不敏感

    if not isinstance(plan, dict):
        raise ValueError("计划不合法：顶层必须是 JSON 对象")

    problems: list[str] = []

    action = plan.get("action")
    if action != "rename":
        problems.append(f"不支持的动作：{action!r}（目前只支持 rename）")

    reason = plan.get("reason")
    if reason is not None and not isinstance(reason, str):
        problems.append("reason 必须是字符串")

    items = plan.get("plan")
    if not isinstance(items, list) or not items:
        problems.append("plan 必须是非空数组")
        items = []

    seen_from: set[str] = set()
    seen_to: set[str] = set()
    result: list[tuple[str, str]] = []

    for i, item in enumerate(items, 1):
        where = f"plan[{i}]"
        if not isinstance(item, dict):
            problems.append(f"{where} 必须是对象")
            continue

        src = item.get("from")
        dst = item.get("to")
        if not isinstance(src, str) or not src.strip():
            problems.append(f"{where}.from 缺失或不是非空字符串")
            continue
        if not isinstance(dst, str) or not dst.strip():
            problems.append(f"{where}.to 缺失或不是非空字符串")
            continue

        # --- from：绝对路径 / 盘符 / ".." 一律拒绝 ---
        if Path(src).is_absolute() or Path(src).drive or ":" in src:
            problems.append(f"{where}.from 路径越界：不能是绝对路径或带盘符：{src!r}")
            continue
        if ".." in Path(src).parts:
            problems.append(f"{where}.from 路径越界：不允许出现 '..'：{src!r}")
            continue

        src_path = (root / src).resolve()
        if not src_path.is_relative_to(root):
            problems.append(f"{where}.from 路径越界（不在工作目录内）：{src!r}")
            continue
        if not src_path.exists():
            problems.append(f"{where}.from 文件不存在：{src!r}")
            continue
        if not src_path.is_file():
            problems.append(f"{where}.from 不是文件：{src!r}")
            continue
        canonical_src = cand_map.get(src.casefold())
        if canonical_src is None:
            problems.append(f"{where}.from 不在候选列表中（模型编造的文件名？）：{src!r}")
            continue

        # --- to：只能是文件名，不能带路径 ---
        if Path(dst).is_absolute() or Path(dst).drive or ":" in dst:
            problems.append(f"{where}.to 不能是绝对路径或带盘符：{dst!r}")
            continue
        if "/" in dst or "\\" in dst:
            problems.append(f"{where}.to 只能是一个文件名，不能包含路径分隔符：{dst!r}")
            continue
        if dst in (".", ".."):
            problems.append(f"{where}.to 不能是 {dst!r}")
            continue

        if canonical_src.casefold() in seen_from:
            problems.append(f"{where}.from 重复出现：{canonical_src!r}")
            continue
        if dst.casefold() in seen_to:
            problems.append(f"{where}.to 重复出现：{dst!r}")
            continue

        dst_path = (root / dst).resolve()
        if not dst_path.is_relative_to(root):
            problems.append(f"{where}.to 路径越界：{dst!r}")
            continue
        if dst_path.exists():
            problems.append(f"{where}.to 目标已存在（会覆盖已有文件）：{dst!r}")
            continue

        seen_from.add(canonical_src.casefold())
        seen_to.add(dst.casefold())
        result.append((canonical_src, dst))

    if problems:
        raise ValueError("计划不合法：" + "；".join(problems))
    return result


def main() -> None:
    force_utf8(sys.stdout)
    force_utf8(sys.stderr)

    args = sys.argv[1:]

    # 先剥离开关类参数，再判断 --help（否则 "act.py --pretty -h" 会把 -h 当问题）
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

    if args and args[0] in ("-h", "--help"):
        print(__doc__)
        return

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

        record, data = run_question(
            question,
            source="act",
            model=model,
            base_url=base_url,
            call=lambda q=question: ask_json(client, model, q),
            answer_to_text=lambda d: json.dumps(d, ensure_ascii=False),
        )

        if record["status"] == "error":
            failures += 1
            print(f"[问题 {i}] 失败：{record['error']}", file=sys.stderr)
            if not batch:
                sys.exit(1)
            continue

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
