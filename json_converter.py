#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""JSON 与 JSONL 格式双向转换及终端美化打印工具。

本脚本为辅助工具，旨在保留大模型/机器学习管道中 JSONL 流式高效处理优势的同时，
满足人工阅读、审查和编辑数据时的“高可读性”需求。

支持的操作：
1. jsonl2json：将单行流式的 .jsonl 转换为带 2 空格缩进的 .json 数组文件。
2. json2jsonl：将人工编辑过的 .json 数组文件转回单行流式的 .jsonl 文件。
3. view：直接在控制台流式读取并漂亮打印（Pretty Print）.jsonl 文件的内容，支持限制行数。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence


def jsonl_to_json(input_path: str, output_path: str) -> None:
    """将 JSONL 文件转换为格式化的 JSON 数组文件。"""
    if not os.path.exists(input_path):
        print(f"Error: 输入文件不存在: {input_path}", file=sys.stderr)
        sys.exit(1)

    data = []
    try:
        with open(input_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    data.append(json.loads(line))
                except json.JSONDecodeError as e:
                    print(f"Warning: 第 {line_no} 行解析 JSON 失败（已跳过）: {e}", file=sys.stderr)
    except Exception as e:
        print(f"Error: 读取文件时发生未知错误: {e}", file=sys.stderr)
        sys.exit(1)

    try:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"成功转换: {input_path} ({len(data)} 条) -> {output_path}")
    except Exception as e:
        print(f"Error: 写入文件失败: {e}", file=sys.stderr)
        sys.exit(1)


def json_to_jsonl(input_path: str, output_path: str) -> None:
    """将 JSON 数组文件转换为单行流式的 JSONL 文件。"""
    if not os.path.exists(input_path):
        print(f"Error: 输入文件不存在: {input_path}", file=sys.stderr)
        sys.exit(1)

    try:
        with open(input_path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        print(f"Error: 解析 JSON 失败，请确保输入文件是一个有效的 JSON 数组: {e}", file=sys.stderr)
        sys.exit(1)
    except Exception as e:
        print(f"Error: 读取文件时发生未知错误: {e}", file=sys.stderr)
        sys.exit(1)

    if not isinstance(data, list):
        print("Error: JSON 根节点必须是一个数组对象（List）。", file=sys.stderr)
        sys.exit(1)

    try:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for item in data:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
        print(f"成功转换: {input_path} ({len(data)} 条) -> {output_path}")
    except Exception as e:
        print(f"Error: 写入文件失败: {e}", file=sys.stderr)
        sys.exit(1)


def view_jsonl(input_path: str, limit: int | None = None) -> None:
    """在终端漂亮地打印 JSONL 文件的部分或全部内容。"""
    if not os.path.exists(input_path):
        print(f"Error: 输入文件不存在: {input_path}", file=sys.stderr)
        sys.exit(1)

    try:
        count = 0
        with open(input_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, start=1):
                if limit is not None and count >= limit:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                    # 终端美化打印单个 JSON 对象
                    pretty_str = json.dumps(obj, ensure_ascii=False, indent=2)
                    print(f"--- [Index: {count}] (Line: {line_no}) ---")
                    print(pretty_str)
                    count += 1
                except json.JSONDecodeError as e:
                    print(f"Warning: 第 {line_no} 行解析 JSON 失败（已跳过）: {e}", file=sys.stderr)
        print(f"\n预览结束。共展示了 {count} 条样本。")
    except Exception as e:
        print(f"Error: 读取文件或打印时发生错误: {e}", file=sys.stderr)
        sys.exit(1)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="JSON 与 JSONL 格式双向转换及美化打印工具。"
    )
    subparsers = parser.add_subparsers(dest="command", required=True, help="子命令")

    # jsonl2json 子命令
    parser_l2j = subparsers.add_parser("jsonl2json", help="JSONL -> 格式化 JSON")
    parser_l2j.add_argument("input", help="输入的 .jsonl 文件路径")
    parser_l2j.add_argument("output", help="输出的 .json 文件路径")

    # json2jsonl 子命令
    parser_j2l = subparsers.add_parser("json2jsonl", help="格式化 JSON -> JSONL")
    parser_j2l.add_argument("input", help="输入的 .json 文件路径")
    parser_j2l.add_argument("output", help="输出的 .jsonl 文件路径")

    # view 子命令
    parser_view = subparsers.add_parser("view", help="在终端直观预览 JSONL 内容")
    parser_view.add_argument("input", help="输入的 .jsonl 文件路径")
    parser_view.add_argument(
        "--limit",
        type=int,
        default=None,
        help="限制最多展示的条数，默认全部展示",
    )

    args = parser.parse_args(argv)

    if args.command == "jsonl2json":
        jsonl_to_json(args.input, args.output)
    elif args.command == "json2jsonl":
        json_to_jsonl(args.input, args.output)
    elif args.command == "view":
        view_jsonl(args.input, args.limit)


if __name__ == "__main__":
    main()
