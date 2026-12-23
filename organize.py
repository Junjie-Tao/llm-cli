#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""organize.py —— 让模型生成重命名计划，校验后执行 / 撤销。

用法：
    python organize.py --root DIR --rule "把编号补零"     # dry-run：生成、校验、打印，并保存待执行计划
    python organize.py --apply                           # 执行上一次 dry-run 保存的计划（不再问模型）
    python organize.py --undo RUN_ID                     # 按账本撤销

流程：
    扫描候选 → 组 prompt → act.ask_json() → act.validate_plan()
    → dry-run：打印 from → to，并保存到 pending_plan.json
    → --apply：读取 pending_plan.json，按当前文件重新校验后执行
    → --undo：按账本倒序撤销

为什么 dry-run 和 --apply 分开：
    两次若各问一次模型，结果可能不同。所以 --apply 只执行 dry-run 保存下来的同一份计划；
    文件若在期间有变化，重新校验会拒绝。

账本：同目录 actions.jsonl（每行一个 JSON）
    只记成功执行（status=ok）与成功撤销（status=undone）的动作
    字段：ts / run_id / root / from / to / status / error
"""

import json
import sys
import uuid
from datetime import datetime
from pathlib import Path

from act import ask_json, list_candidates, validate_plan
from chat import ChatError, force_utf8, load_config, make_client

BASE_DIR = Path(__file__).resolve().parent
LEDGER_PATH = BASE_DIR / "actions.jsonl"
PENDING_PATH = BASE_DIR / "pending_plan.json"


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]


def load_ledger() -> list[dict]:
    """读取账本；文件不存在返回空列表，坏行跳过。"""
    if not LEDGER_PATH.exists():
        return []
    rows = []
    for line in LEDGER_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def append_ledger(record: dict) -> None:
    with LEDGER_PATH.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_pending(root: Path, rule: str, plan: dict) -> None:
    """保存 dry-run 通过校验的计划，供 --apply 原样使用。"""
    PENDING_PATH.write_text(
        json.dumps(
            {"ts": now_iso(), "root": str(root), "rule": rule, "plan": plan},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def load_pending() -> dict | None:
    if not PENDING_PATH.exists():
        return None
    try:
        return json.loads(PENDING_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def clear_pending() -> None:
    try:
        PENDING_PATH.unlink()
    except FileNotFoundError:
        pass


def build_prompt(rule: str, candidates: list[str]) -> str:
    files = "\n".join(f"- {name}" for name in candidates)
    return (
        "请根据下面的规则，为目录里的文件生成重命名计划。\n\n"
        f"规则：{rule}\n\n"
        f"候选文件（from 只能从下面这些文件名里选，不能编造）：\n{files}\n\n"
        "只输出一个 JSON 对象，结构为：\n"
        '{"action": "rename", "reason": "为什么这样改", '
        '"plan": [{"from": "原文件名", "to": "新文件名"}]}\n'
        "要求：\n"
        "- from 必须原样取自候选列表\n"
        "- to 只能是文件名，不能带目录或路径分隔符\n"
        "- 不能覆盖已存在的文件\n"
        "- 不要输出 Markdown 代码块，不要输出解释文字"
    )


def make_plan(root: Path, rule: str, candidates: list[str]) -> dict:
    api_key, base_url, model = load_config()
    client = make_client(api_key, base_url)
    return ask_json(client, model, build_prompt(rule, candidates))


def run_organize(root: Path, rule: str, *, plan: dict | None = None) -> int:
    """dry-run：扫描 → 拿计划 → 校验 → 打印 → 保存待执行计划。不碰文件。"""
    root = Path(root).resolve()
    if not root.is_dir():
        print(f"找不到目录：{root}", file=sys.stderr)
        return 1

    candidates = list_candidates(root)
    if not candidates:
        print(f"目录里没有文件：{root}", file=sys.stderr)
        return 1

    if plan is None:
        try:
            plan = make_plan(root, rule, candidates)
        except ChatError as exc:
            print(f"模型调用失败：{exc}", file=sys.stderr)
            return 1

    try:
        pairs = validate_plan(plan, root, candidates=candidates)
    except ValueError as exc:
        print(f"计划被拒绝：{exc}", file=sys.stderr)
        return 1

    reason = plan.get("reason")
    if isinstance(reason, str) and reason.strip():
        print(f"理由：{reason}", file=sys.stderr)

    print("（dry-run，未改任何文件）", file=sys.stderr)
    for src, dst in pairs:
        print(f"{src} → {dst}")

    save_pending(root, rule, plan)
    print(f"计划已保存：{PENDING_PATH}", file=sys.stderr)
    print("确认后执行：python organize.py --apply", file=sys.stderr)
    return 0


def execute_pairs(root: Path, pairs: list[tuple[str, str]]) -> int:
    """逐条执行改名：成功记账，失败继续，最后汇总。返回退出码。"""
    run_id = new_run_id()
    print(f"run_id：{run_id}", file=sys.stderr)

    success = 0
    failures = 0
    for src, dst in pairs:
        try:
            (root / src).rename(root / dst)   # Windows 上目标已存在会抛 FileExistsError
        except OSError as exc:
            failures += 1
            print(f"[失败] {src} → {dst}：{exc}", file=sys.stderr)
            continue

        success += 1
        append_ledger({
            "ts": now_iso(),
            "run_id": run_id,
            "root": str(root),
            "from": src,
            "to": dst,
            "status": "ok",
            "error": None,
        })
        print(f"已改名：{src} → {dst}", file=sys.stderr)

    print(f"完成：成功 {success} / 失败 {failures}", file=sys.stderr)
    if success:
        print(f"撤销：python organize.py --undo {run_id}")
    return 1 if failures else 0


def apply_pending() -> int:
    """--apply：执行上一次 dry-run 保存的计划（不再问模型）。"""
    pending = load_pending()
    if not pending:
        print(
            '没有待执行计划：请先运行 python organize.py --root DIR --rule "..." 生成计划',
            file=sys.stderr,
        )
        return 1

    root = Path(str(pending.get("root", "")))
    if not root.is_dir():
        print(f"找不到目录：{root}", file=sys.stderr)
        return 1

    plan = pending.get("plan")
    # 关键：dry-run 之后文件可能变了，执行前按当前状态重新校验
    try:
        pairs = validate_plan(plan, root, candidates=list_candidates(root))
    except ValueError as exc:
        print(f"计划已失效，拒绝执行：{exc}", file=sys.stderr)
        print("（文件在 dry-run 之后有变化，请重新生成计划）", file=sys.stderr)
        return 1

    reason = plan.get("reason") if isinstance(plan, dict) else None
    if isinstance(reason, str) and reason.strip():
        print(f"理由：{reason}", file=sys.stderr)

    rc = execute_pairs(root, pairs)
    clear_pending()
    return rc


def undo_run(run_id: str) -> int:
    """按账本撤销一个 run：先整体校验（to 在、from 不在），再倒序反向执行。"""
    rows = load_ledger()
    mine = [r for r in rows if r.get("run_id") == run_id]
    if not mine:
        print(f"账本里找不到 run_id：{run_id}", file=sys.stderr)
        return 1

    roots = {str(r.get("root")) for r in mine if r.get("root")}
    if len(roots) != 1:
        print(f"这个 run 的 root 不唯一或缺失：{roots}", file=sys.stderr)
        return 1
    root = Path(roots.pop())

    ok_rows = [r for r in mine if r.get("status") == "ok"]
    undone = {(r.get("from"), r.get("to")) for r in mine if r.get("status") == "undone"}
    pending = [r for r in ok_rows if (r.get("from"), r.get("to")) not in undone]

    if not pending:
        print(f"run {run_id} 没有可撤销的动作（可能已经撤销过）", file=sys.stderr)
        return 1

    # 先整体校验：任何一条不满足就整批拒绝，一个文件都不动
    problems = []
    for r in reversed(pending):
        src, dst = r.get("from"), r.get("to")
        if not isinstance(src, str) or not isinstance(dst, str):
            problems.append(f"账本记录不合法：{r!r}")
            continue
        if "/" in src or "\\" in src or "/" in dst or "\\" in dst:
            problems.append(f"账本里的文件名不合法（含路径分隔符）：{src!r} → {dst!r}")
            continue
        if not (root / dst).exists():
            problems.append(f"目标已被改动（找不到 {dst}）：来自 {src}")
            continue
        if (root / src).exists():
            problems.append(f"原文件名已被占用（{src} 已存在），拒绝覆盖")
            continue

    if problems:
        print("撤销被拒绝，未改任何文件：", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        return 1

    success = 0
    failures = 0
    for r in reversed(pending):
        src, dst = r["from"], r["to"]
        try:
            (root / dst).rename(root / src)
        except OSError as exc:
            failures += 1
            print(f"[失败] {dst} → {src}：{exc}", file=sys.stderr)
            continue

        success += 1
        append_ledger({
            "ts": now_iso(),
            "run_id": run_id,
            "root": str(root),
            "from": src,
            "to": dst,
            "status": "undone",
            "error": None,
        })
        print(f"已撤销：{dst} → {src}", file=sys.stderr)

    print(f"撤销完成：成功 {success} / 失败 {failures}", file=sys.stderr)
    return 1 if failures else 0


def main(argv: list[str] | None = None) -> int:
    force_utf8(sys.stdout)
    force_utf8(sys.stderr)

    args = list(sys.argv[1:] if argv is None else argv)
    root_arg = None
    undo_id = None
    apply = False
    rule_parts: list[str] = []

    i = 0
    while i < len(args):
        a = args[i]
        if a in ("-h", "--help"):
            print(__doc__)
            return 0
        if a == "--root":
            if i + 1 >= len(args):
                print("--root 后面要跟目录", file=sys.stderr)
                return 2
            root_arg = args[i + 1]
            i += 2
        elif a == "--rule":
            if i + 1 >= len(args):
                print("--rule 后面要跟规则文本", file=sys.stderr)
                return 2
            rule_parts.append(args[i + 1])
            i += 2
        elif a == "--apply":
            apply = True
            i += 1
        elif a == "--undo":
            if i + 1 >= len(args):
                print("--undo 后面要跟 run_id", file=sys.stderr)
                return 2
            undo_id = args[i + 1]
            i += 2
        elif a.startswith("-"):
            print(f"未知参数：{a}", file=sys.stderr)
            return 2
        else:
            rule_parts.append(a)
            i += 1

    if undo_id:
        return undo_run(undo_id)

    if apply:
        if root_arg or rule_parts:
            print(
                "--apply 只执行上一次 dry-run 保存的计划，不要再带 --root / --rule",
                file=sys.stderr,
            )
            return 2
        return apply_pending()

    if not root_arg:
        print("缺少 --root 目录", file=sys.stderr)
        return 2
    rule = " ".join(rule_parts).strip()
    if not rule:
        print('缺少规则：--rule "把编号补零"', file=sys.stderr)
        return 2
    return run_organize(Path(root_arg), rule)


if __name__ == "__main__":
    sys.exit(main())
