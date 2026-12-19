"""
C5: contracts of the label and audience policy moved out of `runtime/engine.py`.

C5 is mechanical, so behaviour is pinned by the existing suite and goldens. These tests pin the
seams the move created: the security modules never import the runtime, scope evaluation is
pure and receives the members' tiers from its caller, the engine reads tiers only where the
evaluation uses them, the snapshot entity filter checks the audience-capped tier it is given,
and the engine's compatibility delegates return what the module functions return.
"""

from __future__ import annotations

import ast
import inspect
from datetime import timedelta
from pathlib import Path
from typing import Any

import pytest

from cat_ai.config import load_config
from cat_ai.perception.identity import ResolvedIdentity
from cat_ai.runtime.engine import CognitiveEngine
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    InformationLabel,
    PermissionTier,
    utc_now,
)
from cat_ai.schemas.executive import (
    DirectToolCallSpec,
    ExecuteToolsOutput,
    GoalRecord,
    RespondOutput,
)
from cat_ai.schemas.state import SituationalState
from cat_ai.security import commitment_labels, efference_labels
from cat_ai.security.context_assembler import (
    FAIL_CLOSED_SCOPE,
    goal_visible_to_audience,
    owner_scoped_observation_label,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    audience_capped_read_tier,
    evaluate_stream_scopes,
    is_sender_admitted_for_turn,
)
from cat_ai.state.world_state import WindowTurn

SECURITY_DIR = Path(__file__).resolve().parents[1] / "src" / "cat_ai" / "security"
NOW = utc_now()

OWNER, HOUSEHOLD, GUEST, UNTRUSTED = (
    PermissionTier.OWNER,
    PermissionTier.HOUSEHOLD,
    PermissionTier.GUEST,
    PermissionTier.UNTRUSTED,
)


def _sit(mode: str, members: tuple[str, ...] = (), stream_id: str = "s1") -> SituationalState:
    return SituationalState(
        stream_id=stream_id,
        audience_mode=mode,  # type: ignore[arg-type]
        known_audience_ids=members,
        updated_at=NOW,
    )


def _label(*scopes: str, tainted: bool = False) -> InformationLabel:
    return InformationLabel(
        visibility_constraints=scopes,
        capture_policy=CapturePolicy.NORMAL,
        provenance="external_untrusted" if tainted else "user_stated",
        context_tainted=tainted,
        retention_class="raw",
        content_expires_at=None,
        source_ids=("src",),
    )


def _turn(
    speaker: str | None,
    tier: PermissionTier,
    content: str = "hello",
    *,
    confidence: float = 0.95,
    efference: bool = False,
    label: InformationLabel | None = None,
    seq: int = 1,
) -> WindowTurn:
    return WindowTurn(
        event_id=f"e-{speaker}-{seq}",
        stream_id="s1",
        speaker_person_id=speaker,
        speaker_label=speaker or "?",
        speaker_permission=tier,
        identity_confidence=confidence,
        content=content,
        is_efference_copy=efference,
        timestamp=NOW,
        label=label if label is not None else _label("household"),
        seq=seq,
    )


def _ident(person: str, tier: PermissionTier, confidence: float = 0.95) -> ResolvedIdentity:
    return ResolvedIdentity(
        person_id=person,
        display_name=person,
        permission_tier=tier,
        identity_confidence=confidence,
    )


# ---------------------------------------------------------------------------
# Dependency direction (plan §3: no domain service imports the runtime)
# ---------------------------------------------------------------------------


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text())
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            out.add(node.module)
        elif isinstance(node, ast.Import):
            out.update(a.name for a in node.names)
    return out


@pytest.mark.parametrize("path", sorted(SECURITY_DIR.glob("*.py")), ids=lambda p: p.name)
def test_c5_security_modules_never_import_the_runtime(path: Path) -> None:
    imported = _imported_modules(path)
    assert not {m for m in imported if m.startswith("cat_ai.runtime")}, imported
    assert "CognitiveEngine" not in path.read_text()


@pytest.mark.parametrize(
    "module", [commitment_labels, efference_labels], ids=lambda m: m.__name__
)
def test_c5_label_policy_modules_are_synchronous(module: Any) -> None:
    """Pure helper libraries: no coroutine functions, so no storage or network access."""
    for name, fn in inspect.getmembers(module, inspect.isfunction):
        if fn.__module__ == module.__name__:
            assert not inspect.iscoroutinefunction(fn), name


def test_c5_scope_evaluation_is_synchronous() -> None:
    assert not inspect.iscoroutinefunction(evaluate_stream_scopes)
    assert "member_tiers" in inspect.signature(evaluate_stream_scopes).parameters


# ---------------------------------------------------------------------------
# Scope evaluation: storage snapshot in the engine, pure evaluation in policy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("sit", "tiers", "kwargs", "expected"),
    [
        pytest.param(
            _sit("private_dm", ("alice",), "dm:alice"),
            {"alice": OWNER},
            {"current_speaker_id": "alice", "current_speaker_tier": OWNER},
            ("private:alice", "household", "stream:dm:alice", "public"),
            id="owner-dm",
        ),
        pytest.param(
            _sit("private_dm", ("gus",), "dm:gus"),
            {"gus": GUEST},
            {"current_speaker_id": "gus", "current_speaker_tier": GUEST},
            ("private:gus", "stream:dm:gus", "public"),
            id="guest-dm-no-household",
        ),
        pytest.param(
            _sit("complete_member_list", ("alice", "bob")),
            {"alice": OWNER},
            {},
            ("stream:s1", "public"),
            id="member-missing-from-tiers-is-not-trusted",
        ),
        pytest.param(
            _sit("complete_member_list", ()),
            {},
            {},
            ("stream:s1", "public"),
            id="empty-roster-is-not-all-trusted",
        ),
        pytest.param(
            _sit("private_dm", ("alice",), "dm:alice"),
            {"alice": OWNER},
            {"current_speaker_id": "mallory", "current_speaker_tier": OWNER},
            ("public",),
            id="non-member-speaker",
        ),
        pytest.param(
            _sit("private_dm", ("alice",), "dm:alice"),
            {"alice": OWNER},
            {"recent_turns": (_turn("alice", OWNER, confidence=0.5),)},
            ("public",),
            id="low-confidence-recent-turn",
        ),
        pytest.param(
            _sit("partial_unknown", ("alice",)),
            {},
            {"current_speaker_id": "alice", "current_speaker_tier": OWNER},
            ("household", "stream:s1", "public"),
            id="room-owner",
        ),
        pytest.param(
            _sit("partial_unknown", ("alice",)),
            {},
            {"recent_turns": (_turn("gus", GUEST),)},
            ("stream:s1", "public"),
            id="room-with-guest-in-window",
        ),
    ],
)
async def test_c5_allowed_scopes_snapshot_then_evaluate(
    sit: SituationalState,
    tiers: dict[str, PermissionTier],
    kwargs: dict[str, Any],
    expected: tuple[str, ...],
) -> None:
    calls: list[tuple[str, ...]] = []

    class _Store:
        async def get_person_tiers(self, ids: tuple[str, ...]) -> dict[str, PermissionTier]:
            calls.append(ids)
            return dict(tiers)

    class _Engine:
        store = _Store()

    got = await CognitiveEngine._allowed_scopes_for_stream(_Engine(), sit, **kwargs)  # type: ignore[arg-type]
    assert got == expected
    assert got == evaluate_stream_scopes(sit, member_tiers=tiers, **kwargs)
    # The engine reads tiers only when the evaluation consults them.
    reads_tiers = sit.audience_mode != "partial_unknown" and bool(sit.known_audience_ids)
    assert calls == ([sit.known_audience_ids] if reads_tiers else [])


# ---------------------------------------------------------------------------
# Read-entity filter and the audience-capped read tier
# ---------------------------------------------------------------------------


def test_c5_entity_read_filter_checks_the_tier_it_is_given() -> None:
    policy = SecurityPolicyEngine(load_config("config").security)
    resource = "home.lock:front"
    assert policy.can_read_resource(resource, permission_tier=HOUSEHOLD)
    assert not policy.can_read_resource(resource, permission_tier=GUEST)
    for tier in (OWNER, HOUSEHOLD, GUEST, UNTRUSTED):
        filt = policy.entity_read_filter(permission_tier=tier, speaker_person_id="alice")
        assert filt(resource) == policy.can_read_resource(
            resource, permission_tier=tier, speaker_person_id="alice"
        ), tier


def test_c5_audience_capped_read_tier() -> None:
    owner = _ident("alice", OWNER)
    full = ("private:alice", "household", "stream:dm:alice", "public")
    dm = _sit("private_dm", ("alice",), "dm:alice")
    room = _sit("partial_unknown", ("alice", "bob"))
    # Private DM: the owner keeps the owner tier.
    assert audience_capped_read_tier(sit=dm, ident=owner, allowed_scopes=full) == OWNER
    # Shared room with another member, or a non-owner recent turn: capped to household.
    assert audience_capped_read_tier(sit=room, ident=owner, allowed_scopes=full) == HOUSEHOLD
    solo = _sit("partial_unknown", ("alice",))
    assert audience_capped_read_tier(sit=solo, ident=owner, allowed_scopes=full) == OWNER
    assert (
        audience_capped_read_tier(
            sit=solo,
            ident=owner,
            allowed_scopes=full,
            recent_turns=(_turn("bob", HOUSEHOLD),),
        )
        == HOUSEHOLD
    )
    # No "household" scope: guest, or untrusted for an untrusted speaker.
    pub = ("stream:s1", "public")
    assert audience_capped_read_tier(sit=room, ident=owner, allowed_scopes=pub) == GUEST
    assert (
        audience_capped_read_tier(sit=room, ident=_ident("m", UNTRUSTED), allowed_scopes=pub)
        == UNTRUSTED
    )


def test_c5_sender_admission_for_untrusted_speakers() -> None:
    untrusted = _ident("mallory", UNTRUSTED)
    assert is_sender_admitted_for_turn(_sit("partial_unknown"), untrusted)
    assert not is_sender_admitted_for_turn(
        _sit("complete_member_list", ("mallory",)), untrusted
    )
    assert is_sender_admitted_for_turn(
        _sit("complete_member_list", ("bob",)), _ident("bob", HOUSEHOLD)
    )


# ---------------------------------------------------------------------------
# Label helpers
# ---------------------------------------------------------------------------


def test_c5_goal_visibility_fails_closed() -> None:
    def goal(*scopes: str, label: InformationLabel | None = None) -> GoalRecord:
        return GoalRecord(
            stream_id="s1",
            owner_person_id="alice",
            visibility_scope=scopes[0] if scopes else "",
            visibility_constraints=scopes,
            summary="x",
            status="active",
            label=label,
            created_at=NOW,
            updated_at=NOW,
        )

    allowed = ("household", "stream:s1", "public")
    assert goal_visible_to_audience(goal("household"), allowed)
    assert not goal_visible_to_audience(goal("household"), ())
    assert not goal_visible_to_audience(goal("household", "private:alice"), allowed)
    assert not goal_visible_to_audience(goal(FAIL_CLOSED_SCOPE), (*allowed, FAIL_CLOSED_SCOPE))
    assert not goal_visible_to_audience(
        goal("household", label=_label("private:alice")), allowed
    )


def test_c5_owner_scoped_observation_label_delegate() -> None:
    base = _label("household")
    assert CognitiveEngine._owner_scoped_observation_label(base, "alice") == (
        owner_scoped_observation_label(base, "alice")
    )
    assert owner_scoped_observation_label(base, "alice").visibility_constraints == (
        "private:alice",
    )
    assert owner_scoped_observation_label(_label("private:bob"), "alice").visibility_constraints == (
        FAIL_CLOSED_SCOPE,
    )


def _bundle(text: str, label: InformationLabel) -> ContextBundle:
    frag = ContextFragment(
        fragment_id="f1", kind="current_utterance", content=text, label=label
    )
    return ContextBundle(
        purpose="test", target_stream_id="s1", fragments=(frag,), effective_label=label
    )


def test_c5_commitment_label_takes_the_durability_verdict_from_the_caller() -> None:
    clean = _label("household")
    bundle = _bundle("please turn on the porch light", clean)
    guest_turn = _turn(
        "gus",
        GUEST,
        "set the thermostat to 91",
        label=_label("public", tainted=True).model_copy(
            update={"content_expires_at": NOW + timedelta(days=7)}
        ),
    )
    # A reply with no durable values: the caller's verdict decides whether to look further.
    reply = RespondOutput(streamable_reply="ok")
    for verdict in (False, True):
        assert (
            commitment_labels.resolve_commitment_label(
                out=reply,
                commitment_bundle=bundle,
                admitted_window_turns=(guest_turn,),
                speaker_person_id="alice",
                has_durable_commitment=verdict,
            )
            == clean
        )
    # An argument only the guest's turn supplies combines the guest's label.
    out = ExecuteToolsOutput(
        direct_tool_calls=(
            DirectToolCallSpec(
                toolset="home", tool_name="home.set_thermostat", arguments={"target_f": 91}
            ),
        ),
    )
    got = commitment_labels.resolve_commitment_label(
        out=out,
        commitment_bundle=bundle,
        admitted_window_turns=(guest_turn,),
        speaker_person_id="alice",
        has_durable_commitment=True,
    )
    assert got.context_tainted
    assert got.content_expires_at == guest_turn.effective_label.content_expires_at


def test_c5_efference_label_delegate_matches_module() -> None:
    kwargs: dict[str, Any] = {
        "reply_text": "the code is 4417",
        "percept_content": "what is it",
        "percept_label": _label("household"),
        "broad_bundle": _bundle("what is it", _label("household")),
        "recalled_fragments": (),
        "public_watch_fragments": (),
        "admitted_window_turns": (
            _turn("alice", OWNER, "the code is 4417", label=_label("private:alice"), seq=3),
        ),
        "current_seq": 4,
    }
    via_engine = CognitiveEngine._compute_efference_label(**kwargs)
    assert via_engine == efference_labels.compute_efference_label(**kwargs)
    assert via_engine == efference_labels.compute_efference(**kwargs)[0]
    # The reply quotes Alice's private turn, so it keeps that turn's audience constraint.
    assert "private:alice" in via_engine.visibility_constraints
