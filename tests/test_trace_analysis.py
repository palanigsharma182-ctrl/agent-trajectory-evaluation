import json

import pytest

from research_agent.trace_analysis import compare, first_action_difference, load_trace


def trace(trace_id, delivered=False, *, with_ranges=True, can_check_selection=True):
    def event(kind, **data):
        number = len(events) + 1
        return {"trace_id": trace_id, "schema_version": 1, "sequence": number,
                "event_id": f"{trace_id}:{number}", "event_type": kind,
                "source_ref": {"checkpoint_id": f"ck-{number}"}, "provenance": "reconstructed", "data": data}

    events = []
    if delivered:
        events.append(event("action.executed", round=3, type="search_more", added_ids=["c8"]))
    events.append(event("context.built", ranges=[
        {"chunk_id": "c8", "start": 0, "end": 80 if delivered else 0},
    ] if with_ranges else None))
    events.append(event("routing.decided", next_node="generate", pending_actions=None, proposed_action_count=0,
                        rounds_remaining=0 if delivered else 1, unread_chunks=0, recall_pending=False))
    events.append(event("task.finished", citation_ids=["c8"] if delivered else [],
                        selected_ids=["c6", "c8"] if delivered else ["c6"] if can_check_selection else None,
                        reading_stop="evidence_sufficient" if delivered else None,
                        group_status={"group1": "answered" if delivered else "partial"}))
    return {"trace_id": trace_id, "question": "Decoder?"}, events


def test_pair_distinguishes_empty_locator_from_text_and_points_to_exit():
    result = compare(trace("control", delivered=True), trace("new"),
                     {"question": "Decoder?", "gold_chunk_ids": ["c8"]})
    control, candidate = result["control"], result["candidate"]
    assert control["reference_evidence"][0]["status"] == "cited"
    assert control["reference_evidence"][0]["events"]["selected"]["event_id"] == "control:1"
    assert candidate["reference_evidence"][0]["status"] == "not_selected"
    assert candidate["reference_evidence"][0]["delivered"] is False
    assert candidate["reference_evidence"][0]["recorded_candidate_hit"] is None
    assert candidate["exit"]["signal"] == "evidence_gap_without_action"
    assert candidate["exit"]["route_event"]["event_id"] == "new:2"
    assert candidate["exit"]["recorded_reading_stop"] is None


def test_missing_recorded_ranges_and_selection_are_unknown():
    result = compare(trace("control", delivered=True),
                     trace("new", with_ranges=False, can_check_selection=False),
                     {"question": "Decoder?", "gold_chunk_ids": ["c8"]})
    evidence = result["candidate"]["reference_evidence"][0]
    assert evidence["selected"] is None
    assert evidence["delivered"] is None
    assert evidence["cited"] is False
    assert evidence["status"] == "selection_unknown"


@pytest.mark.parametrize("missing_field", ["proposed_action_count", "pending_actions"])
def test_route_with_missing_action_fields_is_not_classified_as_no_action(missing_field):
    candidate = trace("new")
    del candidate[1][1]["data"][missing_field]
    result = compare(trace("control", delivered=True), candidate,
                     {"question": "Decoder?", "gold_chunk_ids": ["c8"]})
    assert result["candidate"]["exit"]["signal"] is None


def test_load_rejects_events_from_another_run(tmp_path):
    manifest, events = trace("new")
    manifest.update(schema_version=1, event_count=len(events))
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    events[-1]["trace_id"] = "control"
    (tmp_path / "events.jsonl").write_text("\n".join(map(json.dumps, events)))
    with pytest.raises(ValueError, match="混入其他运行"):
        load_trace(tmp_path)


def test_compare_requires_matching_question():
    with pytest.raises(ValueError, match="问题不一致"):
        compare(trace("control"), trace("new"), {"question": "Wrong question", "gold_chunk_ids": ["c8"]})


def test_compare_finds_first_recorded_action_difference():
    old = {"event_id": "old-10", "event_type": "action.proposed",
           "data": {"round": 1, "type": "expand_unit"}}
    new = {"event_id": "new-11", "event_type": "action.proposed",
           "data": {"round": 1, "type": "read_structure"}}
    difference = first_action_difference([old], [new])
    assert difference["round"] == 1
    assert difference["control_events"][0]["event_id"] == "old-10"
    assert difference["candidate_types"] == ["read_structure"]
    assert first_action_difference([old], []) is None
