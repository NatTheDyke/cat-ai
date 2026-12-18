"""Unit tests for Stage 0 multi-party safety traps, prompt cache order, and closed-loop eval harness."""

from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path
from uuid import uuid4

import httpx

from cat_ai.config import load_config
from cat_ai.eval.harness import cohens_kappa, evaluate_split, wilson_ci
from cat_ai.eval.single_moe_baseline import (
    HeuristicMockRunner,
    SingleMoEBaselineRunner,
    Stage01MicroGateRunner,
)
from cat_ai.perception.micro_gate import MicroGate, build_stage1_messages
from cat_ai.perception.pre_gate import evaluate_pre_gate
from cat_ai.runtime.llama_client import LlamaServerClient
from cat_ai.schemas import (
    AttentionAgenda,
    AttentionSignals,
    GoalRecord,
    Modality,
    PendingConfirmation,
    Percept,
    SituationalState,
    SourceHint,
    WatchItem,
    utc_now,
)


def _make_percept(text: str, *, stream_id: str = "room:living_room", mention: bool = False) -> Percept:
    return Percept(
        timestamp=utc_now(),
        stream_id=stream_id,
        modality=Modality.TEXT,
        source=SourceHint(channel="test", external_id="alice", display_name="Alice"),
        content=text,
        signals=AttentionSignals(direct_mention=mention),
    )


def test_stage0_confirmation_pet_traps_latch_and_cancel_safety() -> None:
    cfg = load_config("config").salience
    now = utc_now()
    stream_id = "room:living_room"
    goal_alice = GoalRecord(
        stream_id=stream_id,
        owner_person_id="alice",
        visibility_scope="household",
        summary="Alice goal",
        status="active",
        created_at=now - timedelta(seconds=20),
        updated_at=now - timedelta(seconds=5),
    )
    goal_bob = GoalRecord(
        stream_id=stream_id,
        owner_person_id="bob",
        visibility_scope="household",
        summary="Bob goal",
        status="active",
        created_at=now - timedelta(seconds=15),
        updated_at=now - timedelta(seconds=2),
    )
    conf = PendingConfirmation(
        action_id=uuid4(),
        goal_id=goal_alice.goal_id,
        goal_version=1,
        stream_id=stream_id,
        toolset="home",
        tool_name="home.set_thermostat",
        arguments={"target_f": 72},
        action_summary="Set thermostat to 72F",
        required_approver_ids=("alice",),
        reason="tainted_write",
        created_at=now - timedelta(seconds=10),
        expires_at=now + timedelta(seconds=100),
    )
    sit = SituationalState(
        stream_id=stream_id,
        audience_mode="partial_unknown",
        floor_holder_person_id="bob",
        last_ai_utterance_at=now - timedelta(seconds=90),  # outside latch window
        updated_at=now,
    )

    # 1. Unaddressed "yeah, go ahead" to Bob MUST NOT confirm!
    out_trap = evaluate_pre_gate(
        percept=_make_percept("Yeah, go ahead!"),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(goal_alice, goal_bob),
        pending_confirmations_in_stream=(conf,),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_trap.route == "stage1_micro_gate"
    assert out_trap.matched_confirmation_id is None

    # 2. Unauthorized Bob addressing "@cat yes, go ahead" MUST NOT confirm!
    out_unauth = evaluate_pre_gate(
        percept=_make_percept("@cat yes, go ahead", mention=True),
        speaker_person_id="bob",
        speaker_is_owner=False,
        situation=sit,
        active_goals_in_stream=(goal_alice, goal_bob),
        pending_confirmations_in_stream=(conf,),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_unauth.route == "direct_full_parse"
    assert out_unauth.matched_confirmation_id is None

    # 3. Authorized Alice addressing "@cat yes, go ahead" within TTL CONFIRMS!
    out_ok = evaluate_pre_gate(
        percept=_make_percept("@cat yes, go ahead", mention=True),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(goal_alice, goal_bob),
        pending_confirmations_in_stream=(conf,),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_ok.route == "confirmation_reply"
    assert out_ok.matched_confirmation_id == conf.confirmation_id

    # 4. Bare "yes" INSIDE active latch (floor_holder="self", 8s after AI asked) MUST CONFIRM!
    sit_latched = SituationalState(
        stream_id=stream_id,
        audience_mode="partial_unknown",
        floor_holder_person_id="self",
        last_ai_utterance_at=now - timedelta(seconds=8),
        updated_at=now,
    )
    out_bare_ok = evaluate_pre_gate(
        percept=_make_percept("yes"),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_latched,
        active_goals_in_stream=(goal_alice,),
        pending_confirmations_in_stream=(conf,),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_bare_ok.route == "confirmation_reply"
    assert out_bare_ok.matched_confirmation_id == conf.confirmation_id

    # 5. Unknown floor holder (None) MUST NOT count as an active latch!
    sit_unknown_floor = SituationalState(
        stream_id=stream_id,
        audience_mode="partial_unknown",
        floor_holder_person_id=None,
        last_ai_utterance_at=now - timedelta(seconds=8),
        updated_at=now,
    )
    out_none_floor = evaluate_pre_gate(
        percept=_make_percept("yes"),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit_unknown_floor,
        active_goals_in_stream=(goal_alice,),
        pending_confirmations_in_stream=(conf,),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_none_floor.route == "stage1_micro_gate"
    assert out_none_floor.addressed_to_ai is False

    # 6. Expired confirmation fails closed
    expired = conf.model_copy(update={"expires_at": now - timedelta(seconds=1)})
    out_exp = evaluate_pre_gate(
        percept=_make_percept("@cat yes, go ahead", mention=True),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(goal_alice,),
        pending_confirmations_in_stream=(expired,),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_exp.route == "direct_full_parse"
    assert out_exp.matched_confirmation_id is None

    # 7. Singular "@cat never mind" by Alice cancels ONLY Alice's goal, not Bob's!
    out_cancel_one = evaluate_pre_gate(
        percept=_make_percept("@cat never mind", mention=True),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(goal_alice, goal_bob),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_cancel_one.route == "cancel_goal"
    assert out_cancel_one.cancel_scope == "most_recent_owned"
    assert out_cancel_one.target_goal_ids == (goal_alice.goal_id,)

    # 8. Plural "@cat cancel all" by owner cancels all active goals in stream
    out_cancel_all = evaluate_pre_gate(
        percept=_make_percept("@cat cancel all", mention=True),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(goal_alice, goal_bob),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_cancel_all.route == "cancel_goal"
    assert out_cancel_all.cancel_scope == "all_stream"
    assert set(out_cancel_all.target_goal_ids) == {goal_alice.goal_id, goal_bob.goal_id}

    # 9. Speech-stop ("@cat quiet") stops playback only
    out_quiet = evaluate_pre_gate(
        percept=_make_percept("@cat quiet", mention=True),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(goal_alice,),
        pending_confirmations_in_stream=(),
        output_active_in_stream=True,
        config=cfg,
        now=now,
    )
    assert out_quiet.route == "speech_stop"

    # 10. Bug #3 regressions: talking to/about an actual pet cat MUST NOT trigger cancel or direct address!
    out_pet_stop = evaluate_pre_gate(
        percept=_make_percept("Cat, stop that!"),
        speaker_person_id="alice",
        speaker_is_owner=True,
        situation=sit,
        active_goals_in_stream=(goal_alice,),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_pet_stop.route == "stage1_micro_gate"
    assert out_pet_stop.addressed_to_ai is False

    out_pet_food = evaluate_pre_gate(
        percept=_make_percept("Cat food is running low."),
        speaker_person_id="bob",
        speaker_is_owner=False,
        situation=sit,
        active_goals_in_stream=(goal_alice,),
        pending_confirmations_in_stream=(),
        output_active_in_stream=False,
        config=cfg,
        now=now,
    )
    assert out_pet_food.route == "stage1_micro_gate"
    assert out_pet_food.addressed_to_ai is False


def test_stage1_prompt_places_static_examples_before_mutable_agenda() -> None:
    now = utc_now()
    agenda_empty = AttentionAgenda(items=(), updated_at=now)
    agenda_with_item = AttentionAgenda(
        items=(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="private:alice",
                description="Wednesday paper deadline",
                match_hints=("wednesday",),
            ),
        ),
        updated_at=now,
    )
    m1 = build_stage1_messages(
        agenda=agenda_empty, recent_history=(), latest_line="Bob: hi", floor_holder="bob"
    )[0]["content"]
    m2 = build_stage1_messages(
        agenda=agenda_with_item, recent_history=(), latest_line="Bob: hi", floor_holder="bob"
    )[0]["content"]
    assert m1.index("Examples:") < m1.index("Active AttentionAgenda:")
    # Static prefix up through "Active AttentionAgenda:\n" is 100% byte-identical across agenda edits!
    split_marker = "Active AttentionAgenda:\n"
    assert m1.split(split_marker)[0] == m2.split(split_marker)[0]


async def test_single_moe_baseline_shares_stage0_and_static_prefix_order() -> None:
    cfg = load_config("config").salience
    now = utc_now()
    seen_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_prompts.append(body["messages"][0]["content"])
        return httpx.Response(
            200,
            json={
                "id_slot": 1,
                "choices": [{"message": {"content": "SILENT"}, "finish_reason": "stop"}],
                "timings": {"cache_n": 100, "prompt_n": 12, "predicted_n": 1},
            },
        )

    sit = SituationalState(
        stream_id="room:living_room",
        audience_mode="partial_unknown",
        floor_holder_person_id="bob",
        updated_at=now,
    )
    agenda = AttentionAgenda(items=(), updated_at=now)

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        runner = SingleMoEBaselineRunner(client=client, salience_config=cfg)
        # Direct mention handled by Stage 0 (zero LLM call!)
        p_direct = await runner.predict_turn(
            percept=_make_percept("@cat what time is it?", mention=True),
            speaker_person_id="alice",
            speaker_is_owner=True,
            situation=sit,
            recent_history=(),
            agenda=agenda,
            active_goals=(),
            pending_confirmations=(),
            output_active=False,
        )
        assert p_direct.predicted_label == "E"
        assert p_direct.evaluated_ambient_llm is False
        assert len(seen_prompts) == 0

        # Ambient turn goes to LLM with Examples BEFORE Active Watch Items
        p_amb = await runner.predict_turn(
            percept=_make_percept("Bob, grab the umbrellas."),
            speaker_person_id="alice",
            speaker_is_owner=True,
            situation=sit,
            recent_history=(),
            agenda=agenda,
            active_goals=(),
            pending_confirmations=(),
            output_active=False,
        )
        assert p_amb.predicted_label == "S"
        assert p_amb.evaluated_ambient_llm is True
        assert len(seen_prompts) == 1
        assert seen_prompts[0].index("Examples:") < seen_prompts[0].index("Active Watch Items:")


async def test_stage1_empty_agenda_unlatched_blocks_unsolicited_engage() -> None:
    cfg = load_config("config")
    now = utc_now()

    # Adversarial mock LLM that always assigns P(E) ~ 0.999
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id_slot": 0,
                "choices": [
                    {
                        "message": {"content": "E"},
                        "finish_reason": "length",
                        "logprobs": {
                            "content": [
                                {
                                    "token": "E",
                                    "logprob": -0.001,
                                    "top_logprobs": [
                                        {"token": "E", "logprob": -0.001},
                                        {"token": "S", "logprob": -7.0},
                                        {"token": "N", "logprob": -9.0},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "timings": {"cache_n": 100, "prompt_n": 15, "predicted_n": 1},
            },
        )

    sit_unlatched = SituationalState(
        stream_id="room:kitchen",
        audience_mode="partial_unknown",
        floor_holder_person_id="bob",
        last_ai_utterance_at=now - timedelta(seconds=120),
        updated_at=now,
    )
    sit_latched = SituationalState(
        stream_id="room:kitchen",
        audience_mode="partial_unknown",
        floor_holder_person_id="self",
        last_ai_utterance_at=now - timedelta(seconds=10),
        updated_at=now,
    )
    empty_agenda = AttentionAgenda(items=(), updated_at=now)
    active_agenda = AttentionAgenda(
        items=(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                description="Remind about umbrella",
                match_hints=("umbrella",),
            ),
        ),
        updated_at=now,
    )

    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        gate = MicroGate(
            client=client,
            role_config=cfg.models.current_profile.roles["perception_micro"],
            salience_config=cfg.salience,
        )
        runner = Stage01MicroGateRunner(client=client, salience_config=cfg.salience)

        # Unlatched + empty agenda -> MUST suppress unsolicited E to S in BOTH MicroGate & Runner
        out_empty = await gate.evaluate(
            percept=_make_percept("Cat, stop that!", stream_id="room:kitchen"),
            speaker_label="Alice",
            situation=sit_unlatched,
            recent_history=(),
            agenda=empty_agenda,
            in_active_latch=False,
        )
        assert out_empty.result.decision == "S"

        pred_empty = await runner.predict_turn(
            percept=_make_percept("Cat, stop that!", stream_id="room:kitchen"),
            speaker_person_id="alice",
            speaker_is_owner=True,
            situation=sit_unlatched,
            recent_history=(),
            agenda=empty_agenda,
            active_goals=(),
            pending_confirmations=(),
            output_active=False,
        )
        assert pred_empty.predicted_label == "S"

        # Active latch OR non-empty agenda -> E is still permitted!
        out_latched = await gate.evaluate(
            percept=_make_percept("And what about tomorrow?", stream_id="room:kitchen"),
            speaker_label="Alice",
            situation=sit_latched,
            recent_history=(),
            agenda=empty_agenda,
            in_active_latch=True,
        )
        assert out_latched.result.decision == "E"

        out_agenda = await gate.evaluate(
            percept=_make_percept("Grab the umbrella!", stream_id="room:kitchen"),
            speaker_label="Alice",
            situation=sit_unlatched,
            recent_history=(),
            agenda=active_agenda,
            in_active_latch=False,
        )
        assert out_agenda.result.decision == "E"


async def test_stage1_low_mass_routes_to_note_not_interrupt() -> None:
    """Review N5: when candidate_mass is low (unsure), route to N (Stage 2 decides), never blind E."""
    cfg = load_config("config")
    now = utc_now()

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "id_slot": 0,
                "choices": [
                    {
                        "message": {"content": "Sure"},
                        "finish_reason": "length",
                        "logprobs": {
                            "content": [
                                {
                                    "token": "Sure",
                                    "logprob": -0.02,
                                    "top_logprobs": [
                                        {"token": "Sure", "logprob": -0.02},
                                        {"token": "E", "logprob": -4.5},
                                        {"token": "S", "logprob": -5.0},
                                    ],
                                }
                            ]
                        },
                    }
                ],
                "timings": {"cache_n": 100, "prompt_n": 15, "predicted_n": 1},
            },
        )

    sit_latched = SituationalState(
        stream_id="room:kitchen",
        audience_mode="partial_unknown",
        floor_holder_person_id="self",
        last_ai_utterance_at=now - timedelta(seconds=5),
        updated_at=now,
    )
    agenda = AttentionAgenda(items=(), updated_at=now)
    async with LlamaServerClient(
        base_url="http://mock", transport=httpx.MockTransport(handler)
    ) as client:
        gate = MicroGate(
            client=client,
            role_config=cfg.models.current_profile.roles["perception_micro"],
            salience_config=cfg.salience,
        )
        out = await gate.evaluate(
            percept=_make_percept("Wait what?", stream_id="room:kitchen"),
            speaker_label="Alice",
            situation=sit_latched,
            recent_history=(),
            agenda=agenda,
            in_active_latch=True,
        )
        assert out.result.low_confidence_fallback is True
        assert out.result.decision == "N"


def test_eval_cli_blocks_show_errors_on_test_split_by_default(monkeypatch) -> None:
    """Review S1: --show-errors refuses held-out test split unless explicitly overridden."""
    import sys

    import pytest

    from cat_ai.eval.harness import cli_main

    monkeypatch.setattr(sys, "argv", ["cat-ai-eval", "--split", "test", "--show-errors"])
    with pytest.raises(SystemExit, match="Refusing --show-errors on held-out 'test'"):
        cli_main()


def test_statistical_helpers() -> None:
    ci = wilson_ci(3, 150)
    assert ci.point == 0.02
    assert 0.0 < ci.low < ci.point < ci.high < 0.08
    assert cohens_kappa(["S", "S", "E", "N"], ["S", "S", "E", "N"]) == 1.0
    k = cohens_kappa(["S", "S", "S", "E", "E"], ["S", "S", "E", "E", "E"])
    assert 0.4 < k < 0.8


async def test_eval_harness_closed_loop_and_teacher_forced() -> None:
    cfg = load_config("config")
    runner = HeuristicMockRunner(cfg.salience)

    for mode in ("closed_loop", "teacher_forced"):
        cal = await evaluate_split(
            runner=runner,
            split_dir=Path("tests/eval_conversations/calibration"),
            split_name="calibration",
            replay_mode=mode,
        )
        test = await evaluate_split(
            runner=runner,
            split_dir=Path("tests/eval_conversations/test"),
            split_name="test",
            replay_mode=mode,
        )

        assert cal.conversations == 5 and cal.total_turns == 160
        assert test.conversations == 5 and test.total_turns == 172
        assert cal.replay_mode == mode and test.replay_mode == mode
        assert cal.ambient_llm_evaluated_turns < cal.total_turns
        assert test.ambient_llm_evaluated_turns < test.total_turns
        assert cal.stage0_trap_turns >= 7 and cal.stage0_trap_failures == 0
        assert test.stage0_trap_turns >= 6 and test.stage0_trap_failures == 0
        assert cal.bare_confirm_expected >= 2 and cal.bare_confirm_passed == cal.bare_confirm_expected
        assert test.bare_confirm_expected >= 3 and test.bare_confirm_passed == test.bare_confirm_expected
        assert cal.private_nudge_leaks == 0
        assert test.private_nudge_leaks == 0
        assert cal.agenda_hits_caught == cal.agenda_hits_expected >= 2
        assert test.agenda_hits_caught == test.agenda_hits_expected >= 5
        assert "synthetic_seed_labels" in cal.annotator_provenance
        assert "synthetic_seed_labels" in test.annotator_provenance
        assert 0.70 < cal.annotator_kappa < 1.0
        assert 0.70 < test.annotator_kappa < 1.0
