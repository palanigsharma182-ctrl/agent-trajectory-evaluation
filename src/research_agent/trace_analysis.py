"""离线评测 Document Intelligence 的 Trace v1 导出包。"""

import argparse
import json
from pathlib import Path


def load_trace(path: Path) -> tuple[dict, list[dict]]:
    manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1 or not manifest.get("trace_id"):
        raise ValueError("需要有效的 Document Intelligence Trace v1 manifest")
    with (path / "events.jsonl").open(encoding="utf-8") as file:
        events = [json.loads(line) for line in file if line.strip()]
    if not events or len(events) != manifest.get("event_count"):
        raise ValueError("events.jsonl 与 manifest 中的事件数不一致")
    seen = set()
    for sequence, event in enumerate(events, start=1):
        if (not isinstance(event, dict) or event.get("schema_version") != 1
                or event.get("trace_id") != manifest["trace_id"]
                or event.get("sequence") != sequence
                or not isinstance(event.get("data"), dict)
                or not isinstance(event.get("event_type"), str)
                or not isinstance(event.get("event_id"), str)
                or not event["event_id"] or event["event_id"] in seen):
            raise ValueError("轨迹混入其他运行的事件，或事件结构、顺序、ID 无效")
        seen.add(event["event_id"])
    return manifest, events


def event_ref(event: dict | None) -> dict | None:
    if event is None:
        return None
    return {key: event.get(key) for key in ("event_id", "event_type", "source_ref", "provenance")}


def evidence_path(chunk_id: str, events: list[dict], finish: dict | None) -> dict:
    retrievals = [e for e in events if e["event_type"] == "retrieval.completed"]
    batches = [e for e in events if e["event_type"] == "context.built"]
    added = [e for e in events if e["event_type"] == "action.executed"]
    final = finish["data"] if finish is not None else {}
    retrieved_in = next((e for e in retrievals if chunk_id in (e["data"].get("candidate_ids") or [])), None)
    selection_events = [(e, "selected_ids") for e in retrievals] + [(e, "added_ids") for e in added]
    selected_in = next((e for e, key in sorted(selection_events, key=lambda item: item[0]["sequence"])
                        if chunk_id in (e["data"].get(key) or [])), None)
    if selected_in is None and chunk_id in (final.get("selected_ids") or []):
        selected_in = finish
    delivered_in = next((e for e in batches if any(
        r.get("chunk_id") == chunk_id
        and type(r.get("start")) is int and type(r.get("end")) is int
        and r["end"] > r["start"]
        for r in (e["data"].get("ranges") or [])
    )), None)

    selected = True if selected_in else False if isinstance(final.get("selected_ids"), list) else None
    range_history_known = bool(finish and batches and all(isinstance(e["data"].get("ranges"), list) for e in batches))
    delivered = True if delivered_in else False if range_history_known else None
    cited = chunk_id in final["citation_ids"] if isinstance(final.get("citation_ids"), list) else None
    # 旧轨迹可能没有完整的召回排名。缺少命中记录不能据此判定召回失败。
    if cited:
        status = "cited"
    elif delivered:
        status = "delivered_not_cited" if cited is False else "citation_unknown"
    elif selected:
        status = "selected_not_delivered" if delivered is False else "delivery_unknown"
    else:
        status = "not_selected" if selected is False else "selection_unknown"
    return {
        "chunk_id": chunk_id,
        "recorded_candidate_hit": True if retrieved_in else None,
        "selected": selected,
        "delivered": delivered,
        "cited": cited,
        "status": status,
        "events": {
            "retrieved": event_ref(retrieved_in),
            "selected": event_ref(selected_in or (finish if selected is False else None)),
            "delivered": event_ref(delivered_in),
            "checked_batches": [event_ref(e) for e in batches] if delivered is False else [],
            "citation": event_ref(finish) if cited is not None else None,
        },
    }


def analyze_trace(manifest: dict, events: list[dict], reference: dict) -> dict:
    finish = next((e for e in reversed(events) if e["event_type"] == "task.finished"), None)
    final = finish["data"] if finish else {}
    routes = [e for e in events if e["event_type"] == "routing.decided" and e["data"].get("next_node") == "generate"]
    route = routes[-1] if routes else None
    decision = route["data"] if route else {}
    budget = decision.get("rounds_remaining")
    group_status = final.get("group_status") or {}
    missing = any((decision.get("requirement_gaps") or {}).values()) or any(
        status in {"partial", "insufficient_evidence"} for status in group_status.values()
    )
    no_action = (missing and type(budget) is int and budget > 0
                 and decision.get("proposed_action_count") == 0
                 and "pending_actions" in decision and decision["pending_actions"] in (None, [])
                 and decision.get("unread_chunks") == 0 and decision.get("recall_pending") is False)
    actions = []
    for event in events:
        if event["event_type"] != "action.executed":
            continue
        data = event["data"]
        actions.append({**{key: data.get(key) for key in ("round", "type", "stop_reason", "added_ids", "detail")},
                        "event": event_ref(event)})
    return {
        "trace_id": manifest["trace_id"],
        "workflow_version": manifest.get("workflow_version"),
        "record_id": manifest.get("record_id"),
        "group_status": group_status,
        "reference_evidence": [evidence_path(chunk, events, finish) for chunk in reference["gold_chunk_ids"]],
        "actions": actions,
        "exit": {
            "recorded_reading_stop": final.get("reading_stop"),
            "rounds_remaining": budget,
            "signal": "evidence_gap_without_action" if no_action else None,
            "route_event": event_ref(route),
            "final_event": event_ref(finish),
        },
        "run_metrics": (reference.get("runs") or {}).get(manifest["trace_id"]),
    }


def first_action_difference(control_events: list[dict], candidate_events: list[dict]) -> dict | None:
    by_arm = []
    for events in (control_events, candidate_events):
        by_round = {}
        for event in events:
            round_number = event["data"].get("round")
            if event["event_type"] == "action.proposed" and type(round_number) is int:
                by_round.setdefault(round_number, []).append(event)
        by_arm.append(by_round)
    control, candidate = by_arm
    for round_number in sorted(control.keys() & candidate.keys()):
        control_types = [e["data"]["type"] for e in control[round_number]]
        candidate_types = [e["data"]["type"] for e in candidate[round_number]]
        if control_types != candidate_types:
            return {"round": round_number, "control_types": control_types, "candidate_types": candidate_types,
                    "control_events": [event_ref(e) for e in control[round_number]],
                    "candidate_events": [event_ref(e) for e in candidate[round_number]]}
    return None


def compare(control: tuple[dict, list[dict]], candidate: tuple[dict, list[dict]], reference: dict) -> dict:
    if not isinstance(reference, dict):
        raise ValueError("评测参考必须是 JSON 对象")
    gold = reference.get("gold_chunk_ids")
    if (not isinstance(gold, list) or not gold or any(not isinstance(chunk, str) or not chunk for chunk in gold)
            or len(set(gold)) != len(gold)):
        raise ValueError("gold_chunk_ids 必须包含互不重复的证据 ID")
    question = reference.get("question")
    if not isinstance(question, str) or not question or any(
        manifest.get("question") != question for manifest, _ in (control, candidate)
    ):
        raise ValueError("评测参考与两条轨迹的问题不一致")
    expected_document = reference.get("document_id")
    document_ids = [manifest.get("document_id") for manifest, _ in (control, candidate)]
    if len({doc for doc in document_ids if doc}) > 1 or (
        expected_document and any(doc != expected_document for doc in document_ids)
    ):
        raise ValueError("评测参考与两条轨迹的文档不一致")
    if control[0]["trace_id"] == candidate[0]["trace_id"]:
        raise ValueError("对照和候选必须来自不同的运行")
    runs = reference.get("runs", {})
    if not isinstance(runs, dict) or any(not isinstance(metrics, dict) for metrics in runs.values()):
        raise ValueError("runs 必须是按 trace_id 键入的计量对象")
    return {
        "schema_version": 1,
        "case_id": reference.get("case_id"),
        "question": question,
        "first_action_difference": first_action_difference(control[1], candidate[1]),
        "control": analyze_trace(*control, reference),
        "candidate": analyze_trace(*candidate, reference),
    }


def render_comparison(report: dict) -> str:
    def observed(value: bool | None) -> str:
        return {True: "是", False: "否", None: "未知"}[value]

    lines = ["# 轨迹对照", "", report["question"], "",
             "| 运行 | 证据 | 选入 | 正文送达 | 最终引用 |",
             "| --- | --- | --- | --- | --- |"]
    for name, arm in [("对照版", report["control"]), ("候选版", report["candidate"])]:
        for item in arm["reference_evidence"]:
            chunk = item["chunk_id"].rsplit(":", 1)[-1]
            lines.append(f"| {name} | `{chunk}` | {observed(item['selected'])} | "
                         f"{observed(item['delivered'])} | {observed(item['cited'])} |")

    difference = report["first_action_difference"]
    if difference:
        control_types = "、".join(difference["control_types"])
        candidate_types = "、".join(difference["candidate_types"])
        lines.extend(["", f"两条轨迹中，最早能对齐的动作类型差异在补证第 {difference['round']} 轮。"
                          f"对照版选择 `{control_types}`，候选版选择 `{candidate_types}`。"])

    for name, arm in [("对照版", report["control"]), ("候选版", report["candidate"])]:
        lines.extend(["", f"## {name}", "", f"运行 `{arm['trace_id']}`",
                      f"回答状态 {'、'.join(arm['group_status'].values()) or '未知'}。"])
        for action in arm["actions"]:
            added = action["added_ids"]
            coverage = f"新增 {len(added)} 块" if added is not None else "新增正文未知"
            stop = f"，`{action['stop_reason']}`" if action["stop_reason"] else ""
            detail = f"（{action['detail']}）" if action.get("detail") else ""
            lines.append(f"- 补证第 {action['round']} 轮 `{action['type']}`，{coverage}{stop}{detail}。"
                         f" 事件 `{action['event']['event_id']}`")
        exit_info = arm["exit"]
        if exit_info["signal"] == "evidence_gap_without_action":
            lines.extend(["", f"退出时仍缺证据，剩余 {exit_info['rounds_remaining']} 轮补证。"
                              f"模型返回空动作，也没有未读或回读正文。"
                              f" 事件 `{exit_info['route_event']['event_id']}`"])
        metrics = arm["run_metrics"]
        if metrics:
            lines.extend(["", "实验计量：" + "，".join(
                f"{label} {metrics[key]}" for key, label in
                (("requests", "调用"), ("input_tokens", "输入 token"), ("output_tokens", "输出 token"),
                 ("unknown_usage", "缺计量调用"))
                if metrics.get(key) is not None
            ) + "。"])
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="对照两条离线问答轨迹")
    parser.add_argument("--control", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True, help="含 question 和 gold_chunk_ids 的评测 JSON")
    parser.add_argument("--out", type=Path, required=True, help="新的报告输出目录")
    args = parser.parse_args()
    try:
        reference = json.loads(args.reference.read_text(encoding="utf-8"))
        report = compare(load_trace(args.control), load_trace(args.candidate), reference)
        report["inputs"] = {key: str(getattr(args, key).resolve()) for key in ("reference", "control", "candidate")}
        args.out.mkdir(parents=True)
        (args.out / "comparison.md").write_text(render_comparison(report), encoding="utf-8")
        (args.out / "comparison.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"轨迹评测失败：{exc}\n")


if __name__ == "__main__":
    main()
