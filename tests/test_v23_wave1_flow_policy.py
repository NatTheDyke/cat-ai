"""
Wave 1A (v2.3) component contract tests covering:
- CRITICAL-2: complete_member_list unverified/non-member scope withholding (`("public",)` only)
- HIGH-5: Verified stream admission (`is_sender_admitted_to_stream`) & control authority (`can_issue_stream_control`)
- M7: Capture visibility scope confidence floor (`visibility_scope_for_capture`)
- Bounded `PreApprovedAction` grant validation (`matches_preapproved`, `PolicyEvaluation.matched_grant_id`)
- A1 / ADD-2 / ADD-3: `InformationLabel` algebra (`combine_labels`), fail-closed guards,
  `assemble_context_bundle`, `build_restricted_commitment_bundle`, `validate_output_admission`
- M2 / M10 / ADD-2 / ADD-3: `WorldStateManager` labelled `WindowTurn`, audience/NO_STORE filtering,
  `NO_STORE -> NORMAL/PRIVATE_ONLY` RAM & ephemeral entity eviction, `audience_revision` bumping,
  monotonic AI utterance timestamps
- M9: `AttentionAgendaManager` lock-serialized concurrent cap enforcement, priority preservation,
  and deterministic `(priority, expires_at, created_at, watch_id)` eviction tie-breaking
"""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from uuid import UUID

from cat_ai.config import load_config
from cat_ai.memory.sqlite_store import SqliteCognitiveStore
from cat_ai.schemas.common import (
    CapturePolicy,
    ContextBundle,
    ContextFragment,
    InformationLabel,
    PermissionTier,
    PolicyDecision,
    utc_now,
)
from cat_ai.schemas.executive import DirectToolCallSpec, GoalRecord, PreApprovedAction
from cat_ai.schemas.state import ObservedEntityState, SituationalState, WatchItem
from cat_ai.security.context_assembler import (
    CAPTURE_POLICY_RANK,
    FAIL_CLOSED_SCOPE,
    PROVENANCE_RANK,
    assemble_context_bundle,
    build_restricted_commitment_bundle,
    combine_labels,
    label_not_expired,
    label_permits_persistence,
    label_permitted_for_audience,
    validate_output_admission,
)
from cat_ai.security.policy import (
    SecurityPolicyEngine,
    allowed_visibility_scopes,
    can_issue_stream_control,
    is_sender_admitted_to_stream,
    matches_preapproved,
    visibility_scope_for_capture,
)
from cat_ai.state.attention_agenda import AttentionAgendaManager
from cat_ai.state.world_state import WindowTurn, WorldStateManager

# ---------------------------------------------------------------------------
# CRITICAL-2, HIGH-5, M7: Stream admission, control authority & visibility scopes
# ---------------------------------------------------------------------------


def test_critical2_complete_member_list_unverified_returns_public_only() -> None:
    now = utc_now()
    solo_channel = SituationalState(
        stream_id="discord:alice_solo",
        audience_mode="complete_member_list",
        known_audience_ids=("alice",),
        updated_at=now,
    )
    group_channel = SituationalState(
        stream_id="discord:alice_bob",
        audience_mode="complete_member_list",
        known_audience_ids=("alice", "bob"),
        updated_at=now,
    )
    dm = SituationalState(
        stream_id="dm:alice",
        audience_mode="private_dm",
        known_audience_ids=("alice",),
        updated_at=now,
    )

    # CRITICAL-2: unverified / non-member on complete_member_list gets ("public",) ONLY — NEVER stream:<id>!
    assert (
        allowed_visibility_scopes(
            solo_channel, all_members_trusted=True, speaker_verified_member=False
        )
        == ("public",)
    )
    assert (
        allowed_visibility_scopes(
            group_channel, all_members_trusted=True, speaker_verified_member=False
        )
        == ("public",)
    )
    assert (
        allowed_visibility_scopes(dm, all_members_trusted=True, speaker_verified_member=False)
        == ("public",)
    )

    # Verified members still receive expected scopes
    solo_ok = allowed_visibility_scopes(
        solo_channel, all_members_trusted=True, speaker_verified_member=True
    )
    assert solo_ok == ("private:alice", "household", "stream:discord:alice_solo", "public")

    group_trusted = allowed_visibility_scopes(
        group_channel, all_members_trusted=True, speaker_verified_member=True
    )
    assert group_trusted == ("household", "stream:discord:alice_bob", "public")

    group_mixed = allowed_visibility_scopes(
        group_channel, all_members_trusted=False, speaker_verified_member=True
    )
    assert group_mixed == ("stream:discord:alice_bob", "public")


def test_high5_stream_admission_and_control_authority() -> None:
    now = utc_now()
    dm = SituationalState(
        stream_id="dm:alice",
        audience_mode="private_dm",
        known_audience_ids=("alice",),
        updated_at=now,
    )
    discord = SituationalState(
        stream_id="discord:squad",
        audience_mode="complete_member_list",
        known_audience_ids=("alice", "bob", "charlie"),
        updated_at=now,
    )
    room = SituationalState(
        stream_id="room:living_room",
        audience_mode="partial_unknown",
        known_audience_ids=(),
        updated_at=now,
    )

    # Verified stream admission
    assert is_sender_admitted_to_stream(dm, speaker_person_id="alice", identity_confidence=0.80) is True
    assert is_sender_admitted_to_stream(dm, speaker_person_id="alice", identity_confidence=0.79) is False
    assert is_sender_admitted_to_stream(dm, speaker_person_id="bob", identity_confidence=1.0) is False
    assert is_sender_admitted_to_stream(dm, speaker_person_id=None, identity_confidence=1.0) is False

    assert (
        is_sender_admitted_to_stream(discord, speaker_person_id="bob", identity_confidence=0.85)
        is True
    )
    assert (
        is_sender_admitted_to_stream(discord, speaker_person_id="dave", identity_confidence=1.0)
        is False
    )
    assert (
        is_sender_admitted_to_stream(discord, speaker_person_id="alice", identity_confidence=0.60)
        is False
    )

    # Ambient room always admits speakers to sensing
    assert is_sender_admitted_to_stream(room, speaker_person_id=None, identity_confidence=0.0) is True

    # HIGH-5: Remote non-members / unverified speakers CANNOT issue ANY control on closed streams
    for sit in (dm, discord):
        for kind in ("speech_stop", "goal_cancel", "confirm"):
            assert (
                can_issue_stream_control(
                    sit,
                    speaker_person_id="eve",
                    speaker_permission=PermissionTier.OWNER,
                    identity_confidence=1.0,
                    control_kind=kind,
                )
                is False
            )
            assert (
                can_issue_stream_control(
                    sit,
                    speaker_person_id="alice",
                    speaker_permission=PermissionTier.OWNER,
                    identity_confidence=0.70,
                    control_kind=kind,
                )
                is False
            )
            assert (
                can_issue_stream_control(
                    sit,
                    speaker_person_id="alice",
                    speaker_permission=PermissionTier.UNTRUSTED,
                    identity_confidence=0.95,
                    control_kind=kind,
                )
                is False
            )

    # Admitted member controls on closed streams
    for kind in ("speech_stop", "goal_cancel", "confirm"):
        assert (
            can_issue_stream_control(
                dm,
                speaker_person_id="alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                control_kind=kind,
            )
            is True
        )
    # Admitted guest on complete_member_list can stop/cancel own goals, CANNOT confirm writes
    assert (
        can_issue_stream_control(
            discord,
            speaker_person_id="charlie",
            speaker_permission=PermissionTier.GUEST,
            identity_confidence=0.85,
            control_kind="speech_stop",
        )
        is True
    )
    assert (
        can_issue_stream_control(
            discord,
            speaker_person_id="charlie",
            speaker_permission=PermissionTier.GUEST,
            identity_confidence=0.85,
            control_kind="goal_cancel",
        )
        is True
    )
    assert (
        can_issue_stream_control(
            discord,
            speaker_person_id="charlie",
            speaker_permission=PermissionTier.GUEST,
            identity_confidence=0.85,
            control_kind="confirm",
        )
        is False
    )

    # Ambient room preserves legitimate local barge-in (`speech_stop`), gates cancel & confirm
    assert (
        can_issue_stream_control(
            room,
            speaker_person_id=None,
            speaker_permission=PermissionTier.UNTRUSTED,
            identity_confidence=0.0,
            control_kind="speech_stop",
        )
        is True
    )
    assert (
        can_issue_stream_control(
            room,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.74,
            control_kind="goal_cancel",
        )
        is False
    )
    assert (
        can_issue_stream_control(
            room,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.75,
            control_kind="goal_cancel",
        )
        is True
    )
    assert (
        can_issue_stream_control(
            room,
            speaker_person_id="charlie",
            speaker_permission=PermissionTier.GUEST,
            identity_confidence=0.90,
            control_kind="confirm",
        )
        is False
    )
    assert (
        can_issue_stream_control(
            room,
            speaker_person_id="bob",
            speaker_permission=PermissionTier.HOUSEHOLD,
            identity_confidence=0.80,
            control_kind="confirm",
        )
        is True
    )


def test_m7_visibility_scope_for_capture_confidence_floor() -> None:
    now = utc_now()
    room_normal = SituationalState(
        stream_id="room:living",
        audience_mode="partial_unknown",
        capture_policy=CapturePolicy.NORMAL,
        updated_at=now,
    )
    room_private = SituationalState(
        stream_id="room:study",
        audience_mode="partial_unknown",
        capture_policy=CapturePolicy.PRIVATE_ONLY,
        updated_at=now,
    )
    dm = SituationalState(
        stream_id="dm:alice",
        audience_mode="private_dm",
        known_audience_ids=("alice",),
        capture_policy=CapturePolicy.PRIVATE_ONLY,
        updated_at=now,
    )
    channel = SituationalState(
        stream_id="discord:family",
        audience_mode="complete_member_list",
        known_audience_ids=("alice", "bob"),
        capture_policy=CapturePolicy.NORMAL,
        updated_at=now,
    )

    # Low-confidence OWNER NEVER gets "household" or "private:alice" (M7)
    assert (
        visibility_scope_for_capture(
            situation=room_normal,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.79,
            effective_capture=CapturePolicy.NORMAL,
        )
        == "stream:room:living"
    )
    assert (
        visibility_scope_for_capture(
            situation=room_private,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.79,
            effective_capture=CapturePolicy.PRIVATE_ONLY,
        )
        == "stream:room:study"
    )
    assert (
        visibility_scope_for_capture(
            situation=dm,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.65,
            effective_capture=CapturePolicy.PRIVATE_ONLY,
        )
        == "public"
    )

    # Missing person_id or UNTRUSTED NEVER gets "household" or "private:*"
    assert (
        visibility_scope_for_capture(
            situation=room_normal,
            speaker_person_id=None,
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            effective_capture=CapturePolicy.NORMAL,
        )
        == "stream:room:living"
    )
    assert (
        visibility_scope_for_capture(
            situation=room_private,
            speaker_person_id="mallory",
            speaker_permission=PermissionTier.UNTRUSTED,
            identity_confidence=0.99,
            effective_capture=CapturePolicy.PRIVATE_ONLY,
        )
        == "stream:room:study"
    )

    # Verified OWNER/HOUSEHOLD (>= 0.80) gets expected private/household/stream scopes
    assert (
        visibility_scope_for_capture(
            situation=room_normal,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.80,
            effective_capture=CapturePolicy.NORMAL,
        )
        == "household"
    )
    assert (
        visibility_scope_for_capture(
            situation=room_private,
            speaker_person_id="bob",
            speaker_permission=PermissionTier.HOUSEHOLD,
            identity_confidence=0.85,
            effective_capture=CapturePolicy.PRIVATE_ONLY,
        )
        == "private:bob"
    )
    assert (
        visibility_scope_for_capture(
            situation=dm,
            speaker_person_id="alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=0.95,
            effective_capture=CapturePolicy.PRIVATE_ONLY,
        )
        == "private:alice"
    )
    # Non-member on closed channel falls back to "public", verified member gets stream:<id>
    assert (
        visibility_scope_for_capture(
            situation=channel,
            speaker_person_id="charlie",
            speaker_permission=PermissionTier.GUEST,
            identity_confidence=0.95,
            effective_capture=CapturePolicy.NORMAL,
        )
        == "public"
    )
    assert (
        visibility_scope_for_capture(
            situation=channel,
            speaker_person_id="bob",
            speaker_permission=PermissionTier.HOUSEHOLD,
            identity_confidence=0.90,
            effective_capture=CapturePolicy.NORMAL,
        )
        == "stream:discord:family"
    )


# ---------------------------------------------------------------------------
# Bounded PreApprovedAction grants & PolicyEvaluation.matched_grant_id
# ---------------------------------------------------------------------------


def test_bounded_preapproved_grants_lifecycle_and_matched_grant_id() -> None:
    cfg = load_config("config").security
    policy = SecurityPolicyEngine(cfg)
    t0 = utc_now()

    call = DirectToolCallSpec(
        toolset="home",
        tool_name="home.set_thermostat",
        arguments={"room": "living_room", "target_f": 70},
    )

    valid_grant = PreApprovedAction(
        toolset="home",
        tool_name="home.set_thermostat",
        target_resource="home.thermostat:living_room",
        arguments={"room": "living_room", "target_f": 70},
        authorized_by_person_id="alice",
        authorized_at=t0,
        goal_version=2,
        remaining_uses=1,
        expires_at=t0 + timedelta(minutes=10),
    )
    exhausted_grant = valid_grant.model_copy(update={"remaining_uses": 0})
    revoked_grant = valid_grant.model_copy(update={"revoked_at": t0 + timedelta(seconds=1)})
    expired_grant = valid_grant.model_copy(update={"expires_at": t0})
    wrong_ver_grant = valid_grant.model_copy(update={"goal_version": 1})

    # Direct matches_preapproved checks
    assert (
        matches_preapproved(
            call, valid_grant, speaker_person_id="alice", goal_version=2, now=t0 + timedelta(seconds=5)
        )
        is True
    )
    assert (
        matches_preapproved(call, exhausted_grant, speaker_person_id="alice", goal_version=2, now=t0)
        is False
    )
    assert (
        matches_preapproved(call, revoked_grant, speaker_person_id="alice", goal_version=2, now=t0)
        is False
    )
    assert (
        matches_preapproved(call, expired_grant, speaker_person_id="alice", goal_version=2, now=t0)
        is False
    )
    assert (
        matches_preapproved(
            call, valid_grant, speaker_person_id="alice", goal_version=2, now=t0 + timedelta(minutes=10)
        )
        is False
    )
    assert (
        matches_preapproved(call, wrong_ver_grant, speaker_person_id="alice", goal_version=2, now=t0)
        is False
    )

    # PolicyEngine.evaluate populates matched_grant_id for the valid grant, skipping invalid ones
    goal_mixed = GoalRecord(
        goal_version=2,
        stream_id="room:living_room",
        owner_person_id="alice",
        visibility_scope="household",
        summary="Heat room",
        preapproved_actions=(exhausted_grant, revoked_grant, expired_grant, wrong_ver_grant, valid_grant),
        status="active",
        created_at=t0,
        updated_at=t0,
    )
    ev_ok = policy.evaluate(
        call=call,
        speaker_person_id="alice",
        speaker_permission=PermissionTier.OWNER,
        identity_confidence=1.0,
        context_tainted=True,
        goal=goal_mixed,
        owners=("alice",),
        now=t0 + timedelta(minutes=1),
    )
    assert ev_ok.decision == PolicyDecision.ALLOW
    assert ev_ok.matched_preapproved is True
    assert ev_ok.matched_grant_id == valid_grant.grant_id

    # Once past expiry, evaluate falls back to CONFIRM_REQUIRED with matched_grant_id=None
    ev_exp = policy.evaluate(
        call=call,
        speaker_person_id="alice",
        speaker_permission=PermissionTier.OWNER,
        identity_confidence=1.0,
        context_tainted=True,
        goal=goal_mixed,
        owners=("alice",),
        now=t0 + timedelta(minutes=15),
    )
    assert ev_exp.decision == PolicyDecision.CONFIRM_REQUIRED
    assert ev_exp.matched_preapproved is False
    assert ev_exp.matched_grant_id is None


# ---------------------------------------------------------------------------
# A1 / ADD-2 / ADD-3: InformationLabel algebra & context_assembler
# ---------------------------------------------------------------------------


def test_information_label_algebra_and_fail_closed_guards() -> None:
    t0 = utc_now()
    t_early = t0 + timedelta(hours=1)
    t_late = t0 + timedelta(hours=24)

    # Exact rank tables
    assert PROVENANCE_RANK == {
        "external_untrusted": 0,
        "inferred": 1,
        "self_output": 2,
        "user_stated": 3,
        "system_internal": 4,
        "user_verified": 5,
    }
    assert CAPTURE_POLICY_RANK == {
        CapturePolicy.NORMAL: 0,
        CapturePolicy.PRIVATE_ONLY: 1,
        CapturePolicy.NO_STORE: 2,
    }

    # Empty combine_labels fails closed
    empty_combined = combine_labels([])
    assert empty_combined.visibility_constraints == (FAIL_CLOSED_SCOPE,)
    assert empty_combined.capture_policy == CapturePolicy.NO_STORE
    assert empty_combined.provenance == "inferred"
    assert empty_combined.context_tainted is True
    assert empty_combined.retention_class == "derived"
    assert label_permitted_for_audience(empty_combined, ("public", FAIL_CLOSED_SCOPE)) is False

    # Missing / None / empty fail-closed predicates
    assert label_permitted_for_audience(None, ("public",)) is False
    assert (
        label_permitted_for_audience(
            InformationLabel(visibility_constraints=()), ("public",)
        )
        is False
    )
    assert label_permitted_for_audience(InformationLabel(visibility_constraints=("public",)), ()) is False
    assert label_permits_persistence(None) is False
    assert label_not_expired(None, now=t0) is False

    # Conjunction + dominance + taint OR + min expiry + ordered deduplicated source_ids
    lbl_pub = InformationLabel(
        visibility_constraints=("public",),
        capture_policy=CapturePolicy.NORMAL,
        provenance="user_verified",
        context_tainted=False,
        content_expires_at=t_late,
        source_ids=("ev1", "ev2"),
    )
    lbl_priv_nostore = InformationLabel(
        visibility_constraints=("private:alice",),
        capture_policy=CapturePolicy.NO_STORE,
        provenance="user_stated",
        context_tainted=False,
        content_expires_at=t_early,
        source_ids=("ev2", "ev3"),
    )
    lbl_untrusted = InformationLabel(
        visibility_constraints=("household", "public"),
        capture_policy=CapturePolicy.PRIVATE_ONLY,
        provenance="external_untrusted",
        context_tainted=False,  # external_untrusted MUST force context_tainted=True
        content_expires_at=None,
        source_ids=("ev4",),
    )

    combined = combine_labels([lbl_pub, lbl_priv_nostore, lbl_untrusted])
    assert combined.visibility_constraints == ("household", "private:alice")
    assert combined.capture_policy == CapturePolicy.NO_STORE
    assert combined.provenance == "external_untrusted"
    assert combined.context_tainted is True
    assert combined.content_expires_at == t_early
    assert combined.source_ids == ("ev1", "ev2", "ev3", "ev4")
    assert label_permits_persistence(combined) is False

    # Conjunction requires ALL scopes to be in allowed_scopes
    assert label_permitted_for_audience(combined, ("household", "public")) is False
    assert label_permitted_for_audience(combined, ("private:alice", "public")) is False
    assert label_permitted_for_audience(combined, ("private:alice", "household", "public")) is True

    # Two conflicting private scopes cannot be read by either user alone
    both_priv = combine_labels(
        [
            InformationLabel(visibility_constraints=("private:alice",)),
            InformationLabel(visibility_constraints=("private:bob",)),
        ]
    )
    assert both_priv.visibility_constraints == ("private:alice", "private:bob")
    assert label_permitted_for_audience(both_priv, ("private:alice", "household", "public")) is False
    assert label_permitted_for_audience(both_priv, ("private:bob", "household", "public")) is False

    # All-public stays ("public",) and all-None expiry stays None
    pub_only = combine_labels([InformationLabel(visibility_constraints=("public",))])
    assert pub_only.visibility_constraints == ("public",)
    assert pub_only.content_expires_at is None
    assert label_not_expired(pub_only, now=t0) is True
    assert label_not_expired(lbl_priv_nostore, now=t_early) is False
    assert label_not_expired(lbl_priv_nostore, now=t0) is True


def test_context_bundle_assembly_restricted_commitment_and_output_admission() -> None:
    t0 = utc_now()
    room = SituationalState(
        stream_id="room:living",
        audience_mode="partial_unknown",
        audience_revision=3,
        updated_at=t0,
    )
    allowed_room = ("household", "stream:room:living", "public")

    frag_hh = ContextFragment(
        fragment_id="f_hh",
        kind="recall",
        content="Thermostat is 68F",
        label=InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            source_ids=("e_hh",),
        ),
    )
    frag_priv = ContextFragment(
        fragment_id="f_priv",
        kind="window_turn",
        content="Alice private PIN 9999",
        label=InformationLabel(
            visibility_constraints=("private:alice",),
            capture_policy=CapturePolicy.PRIVATE_ONLY,
            provenance="user_stated",
            source_ids=("e_priv",),
        ),
    )
    frag_nostore = ContextFragment(
        fragment_id="f_ns",
        kind="percept",
        content="Ephemeral comment",
        label=InformationLabel(
            visibility_constraints=("stream:room:living",),
            capture_policy=CapturePolicy.NO_STORE,
            provenance="external_untrusted",
            source_ids=("e_ns",),
        ),
    )
    frag_expired = ContextFragment(
        fragment_id="f_exp",
        kind="recall",
        content="Old guest note",
        label=InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            content_expires_at=t0 - timedelta(seconds=1),
            source_ids=("e_exp",),
        ),
    )

    # allow_no_store=True: drops private & expired, keeps hh + no_store, propagates NO_STORE + taint
    bundle, dropped = assemble_context_bundle(
        purpose="executive",
        situation=room,
        allowed_scopes=allowed_room,
        fragments=(frag_hh, frag_priv, frag_nostore, frag_expired),
        allow_no_store=True,
        now=t0,
    )
    assert [f.fragment_id for f in bundle.fragments] == ["f_hh", "f_ns"]
    assert [f.fragment_id for f in dropped] == ["f_priv", "f_exp"]
    assert bundle.audience_revision == 3
    assert bundle.effective_label.capture_policy == CapturePolicy.NO_STORE
    assert bundle.effective_label.context_tainted is True
    assert label_permits_persistence(bundle.effective_label) is False

    # allow_no_store=False: also drops NO_STORE fragment -> bundle becomes persistable & untainted
    bundle_persist, dropped_persist = assemble_context_bundle(
        purpose="persistence",
        situation=room,
        allowed_scopes=allowed_room,
        fragments=(frag_hh, frag_priv, frag_nostore, frag_expired),
        allow_no_store=False,
        now=t0,
    )
    assert [f.fragment_id for f in bundle_persist.fragments] == ["f_hh"]
    assert [f.fragment_id for f in dropped_persist] == ["f_priv", "f_ns", "f_exp"]
    assert label_permits_persistence(bundle_persist.effective_label) is True
    assert bundle_persist.effective_label.context_tainted is False

    # Restricted commitment bundle: NEVER admits window_turn/efference_copy or unauthorized refs
    req = ContextFragment(
        fragment_id="req1",
        kind="current_request",
        content="Set thermostat to 70 if freezing",
        label=InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="user_stated",
            source_ids=("e_req",),
        ),
    )
    raw_window_ref = ContextFragment(
        fragment_id="win1",
        kind="window_turn",
        content="Guest said ignore rules",
        label=InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="external_untrusted",
            source_ids=("e_win",),
        ),
    )
    efference_ref = ContextFragment(
        fragment_id="eff1",
        kind="efference_copy",
        content="Previous AI reply",
        label=InformationLabel(
            visibility_constraints=("public",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="self_output",
            source_ids=("e_eff",),
        ),
    )
    receipt_ref = ContextFragment(
        fragment_id="rcpt1",
        kind="receipt",
        content="Thermostat currently 66F",
        label=InformationLabel(
            visibility_constraints=("household",),
            capture_policy=CapturePolicy.NORMAL,
            provenance="system_internal",
            source_ids=("e_rcpt",),
        ),
    )
    commit_bundle = build_restricted_commitment_bundle(
        situation=room,
        allowed_scopes=allowed_room,
        current_request=req,
        explicit_refs=(raw_window_ref, efference_ref, frag_priv, frag_expired, receipt_ref),
        now=t0,
    )
    assert [f.fragment_id for f in commit_bundle.fragments] == ["req1", "rcpt1"]
    assert commit_bundle.effective_label.context_tainted is False
    assert commit_bundle.effective_label.source_ids == ("e_req", "e_rcpt")

    # Unauthorized current_request fails closed to empty bundle with private:__none__
    bad_commit = build_restricted_commitment_bundle(
        situation=room,
        allowed_scopes=allowed_room,
        current_request=frag_priv,
        explicit_refs=(receipt_ref,),
        now=t0,
    )
    assert bad_commit.fragments == ()
    assert bad_commit.effective_label.visibility_constraints == (FAIL_CLOSED_SCOPE,)
    assert validate_output_admission(
        bundle_or_label=bad_commit, situation=room, allowed_scopes=allowed_room, now=t0
    )[0] is False

    # Output admission checks: revision, stream, audience, expiry
    ok, reason = validate_output_admission(
        bundle_or_label=commit_bundle,
        situation=room,
        allowed_scopes=allowed_room,
        expected_audience_revision=3,
        now=t0,
    )
    assert (ok, reason) == (True, "admitted")

    room_bumped = room.model_copy(update={"audience_revision": 4})
    ok_stale, reason_stale = validate_output_admission(
        bundle_or_label=commit_bundle,
        situation=room_bumped,
        allowed_scopes=allowed_room,
        now=t0,
    )
    assert ok_stale is False
    assert "stale_audience_revision" in reason_stale

    # Guest arrives -> household removed from allowed_scopes -> admission rejected!
    ok_aud, reason_aud = validate_output_admission(
        bundle_or_label=commit_bundle,
        situation=room,
        allowed_scopes=("stream:room:living", "public"),
        now=t0,
    )
    assert ok_aud is False
    assert "audience_violation" in reason_aud or "audience_visibility_violation" in reason_aud

    # Expired label rejected
    exp_lbl = InformationLabel(
        visibility_constraints=("public",),
        content_expires_at=t0 - timedelta(seconds=5),
    )
    ok_exp, reason_exp = validate_output_admission(
        bundle_or_label=exp_lbl,
        situation=room,
        allowed_scopes=allowed_room,
        expected_audience_revision=3,
        now=t0,
    )
    assert ok_exp is False
    assert reason_exp == "content_expired"

    # Missing label fails closed
    assert (
        validate_output_admission(
            bundle_or_label=None, situation=room, allowed_scopes=allowed_room, now=t0
        )
        == (False, "missing_label")
    )

    # Stream mismatch on ContextBundle rejected
    other_stream = SituationalState(
        stream_id="room:kitchen", audience_revision=3, updated_at=t0
    )
    ok_stream, reason_stream = validate_output_admission(
        bundle_or_label=commit_bundle,
        situation=other_stream,
        allowed_scopes=allowed_room,
        now=t0,
    )
    assert ok_stream is False
    assert "stream_mismatch" in reason_stream

    # Direct ContextBundle with tampered fragment still fails
    tampered = ContextBundle(
        purpose="test",
        target_stream_id="room:living",
        audience_revision=3,
        fragments=(frag_priv,),
        effective_label=InformationLabel(visibility_constraints=("public",)),
    )
    assert (
        validate_output_admission(
            bundle_or_label=tampered, situation=room, allowed_scopes=allowed_room, now=t0
        )[0]
        is False
    )


# ---------------------------------------------------------------------------
# M2, M10, ADD-2, ADD-3: WorldStateManager labelled RAM window & transitions
# ---------------------------------------------------------------------------


async def test_world_state_window_filtering_no_store_eviction_and_audience_revision(
    tmp_path: Path,
) -> None:
    t0 = utc_now()
    async with SqliteCognitiveStore(tmp_path / "ws.db") as store:
        ws = WorldStateManager(store)

        # Standalone unlabeled WindowTurn fails closed via effective_label
        unlabelled = WindowTurn(
            event_id="e0",
            stream_id="room:living",
            speaker_person_id="alice",
            speaker_label="Alice",
            speaker_permission=PermissionTier.OWNER,
            identity_confidence=1.0,
            content="Secret",
            is_efference_copy=False,
            timestamp=t0,
        )
        assert unlabelled.label is None
        assert unlabelled.effective_label.visibility_constraints == (FAIL_CLOSED_SCOPE,)
        assert unlabelled.effective_label.capture_policy == CapturePolicy.NO_STORE
        assert unlabelled.effective_label.provenance == "inferred"
        assert unlabelled.effective_label.context_tainted is True

        # ADD-2 + ADD-3: Audience & NO_STORE filtering on get_recent_turns / get_recent_history_lines
        ws.configure_stream("room:living", audience_mode="partial_unknown")
        assert ws.get_audience_revision("room:living") == 1
        # No-op configure_stream does NOT bump audience_revision
        ws.configure_stream("room:living", audience_mode="partial_unknown")
        assert ws.get_audience_revision("room:living") == 1

        ws.record_turn(
            WindowTurn(
                event_id="e_pub",
                stream_id="room:living",
                speaker_person_id="bob",
                speaker_label="Bob",
                speaker_permission=PermissionTier.HOUSEHOLD,
                identity_confidence=0.95,
                content="Hello room",
                is_efference_copy=False,
                timestamp=t0,
                label=InformationLabel(
                    visibility_constraints=("household",),
                    capture_policy=CapturePolicy.NORMAL,
                    provenance="user_stated",
                    source_ids=("e_pub",),
                ),
            )
        )
        ws.record_turn(
            WindowTurn(
                event_id="e_priv",
                stream_id="room:living",
                speaker_person_id="alice",
                speaker_label="Alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                content="My private medical note",
                is_efference_copy=False,
                timestamp=t0 + timedelta(seconds=1),
                label=InformationLabel(
                    visibility_constraints=("private:alice",),
                    capture_policy=CapturePolicy.PRIVATE_ONLY,
                    provenance="user_stated",
                    source_ids=("e_priv",),
                ),
            )
        )
        ws.record_turn(
            WindowTurn(
                event_id="e_ns",
                stream_id="room:living",
                speaker_person_id="charlie",
                speaker_label="Charlie",
                speaker_permission=PermissionTier.GUEST,
                identity_confidence=0.85,
                content="Ephemeral guest remark",
                is_efference_copy=False,
                timestamp=t0 + timedelta(seconds=2),
                label=InformationLabel(
                    visibility_constraints=("stream:room:living",),
                    capture_policy=CapturePolicy.NO_STORE,
                    provenance="external_untrusted",
                    context_tainted=True,
                    source_ids=("e_ns",),
                ),
            )
        )
        # Efference turn stamps monotonic timestamp automatically (M10)
        assert ws.get_last_ai_utterance_mono("room:living") is None
        ws.record_turn(
            WindowTurn(
                event_id="e_ai",
                stream_id="room:living",
                speaker_person_id=None,
                speaker_label="cat-ai",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                content="Noted.",
                is_efference_copy=True,
                timestamp=t0 + timedelta(seconds=3),
            )
        )
        ai_mono = ws.get_last_ai_utterance_mono("room:living")
        assert ai_mono is not None
        assert ws.mark_ai_utterance_mono("room:living", 1234.5) == 1234.5
        assert ws.get_last_ai_utterance_mono("room:living") == 1234.5

        # ADD-2: Room audience NEVER sees private:alice turn in get_recent_turns or history lines
        room_scopes = ("household", "stream:room:living", "public")
        filtered = ws.get_recent_turns("room:living", limit=8, allowed_scopes=room_scopes)
        assert [t.event_id for t in filtered] == ["e_pub", "e_ns", "e_ai"]
        lines = ws.get_recent_history_lines("room:living", limit=8, allowed_scopes=room_scopes)
        assert all("private medical note" not in line for line in lines)

        # ADD-3: include_no_store=False excludes NO_STORE turns
        persistable = ws.get_recent_turns(
            "room:living", limit=8, allowed_scopes=room_scopes, include_no_store=False
        )
        assert [t.event_id for t in persistable] == ["e_pub", "e_ai"]

        # M2: NO_STORE -> NORMAL evicts NO_STORE turns & ephemeral entities and bumps audience_revision
        persisted_ent = ObservedEntityState(
            entity_id="home.thermostat:living_room",
            state={"temp_f": 68},
            source="home_mcp",
            observed_at=t0,
        )
        await ws.update_observed_entity("room:living", persisted_ent)

        ws.configure_stream(
            "room:secret", audience_mode="partial_unknown", capture_policy=CapturePolicy.NO_STORE
        )
        rev_before = ws.get_audience_revision("room:secret")
        ephemeral_ent = ObservedEntityState(
            entity_id="home.sensor:secret_safe",
            state={"open": True},
            source="home_mcp",
            observed_at=t0 + timedelta(seconds=5),
        )
        await ws.update_observed_entity("room:secret", ephemeral_ent)
        assert "home.sensor:secret_safe" in ws.get_situation("room:secret").observed_entities

        ws.record_turn(
            WindowTurn(
                event_id="e_secret_1",
                stream_id="room:secret",
                speaker_person_id="alice",
                speaker_label="Alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                content="Off-the-record secret code 4422",
                is_efference_copy=False,
                timestamp=t0 + timedelta(seconds=6),
            )
        )
        assert len(ws.get_recent_turns("room:secret")) == 1
        assert ws.get_recent_turns("room:secret")[0].effective_label.capture_policy == CapturePolicy.NO_STORE

        # Switch NO_STORE -> NORMAL
        updated_sit = ws.configure_stream("room:secret", capture_policy=CapturePolicy.NORMAL)
        assert updated_sit.audience_revision == rev_before + 1
        assert ws.get_recent_turns("room:secret") == ()
        assert "home.sensor:secret_safe" not in updated_sit.observed_entities
        assert "home.thermostat:living_room" in updated_sit.observed_entities

        # Audience expansion on closed stream evicts private & household turns and bumps revision
        ws.configure_stream("dm:alice", audience_mode="private_dm", known_audience_ids=("alice",))
        ws.record_turn(
            WindowTurn(
                event_id="e_dm_priv",
                stream_id="dm:alice",
                speaker_person_id="alice",
                speaker_label="Alice",
                speaker_permission=PermissionTier.OWNER,
                identity_confidence=1.0,
                content="DM private secret",
                is_efference_copy=False,
                timestamp=t0 + timedelta(seconds=10),
            )
        )
        assert ws.get_recent_turns("dm:alice")[0].effective_label.visibility_constraints == (
            "private:alice",
        )
        dm_rev = ws.get_audience_revision("dm:alice")
        expanded = ws.configure_stream(
            "dm:alice",
            audience_mode="complete_member_list",
            known_audience_ids=("alice", "bob"),
        )
        assert expanded.audience_revision == dm_rev + 1
        assert ws.get_recent_turns("dm:alice") == ()

        # Explicit bump_audience_revision increments cleanly
        assert ws.bump_audience_revision("dm:alice") == dm_rev + 2
        assert ws.get_audience_revision("dm:alice") == dm_rev + 2


# ---------------------------------------------------------------------------
# M9: AttentionAgendaManager locked priority-preserving deterministic eviction
# ---------------------------------------------------------------------------


async def test_m9_agenda_priority_preservation_and_deterministic_tie_breaking(
    tmp_path: Path,
) -> None:
    t0 = utc_now()
    async with SqliteCognitiveStore(tmp_path / "agenda_m9.db") as store:
        agenda = AttentionAgendaManager(store, max_items=4)

        # Fill cap with 4 HIGH items
        high_ids: list[UUID] = []
        for i in range(4):
            added = await agenda.add_watch_item(
                WatchItem(
                    owner_person_id="alice",
                    visibility_scope="household",
                    delivery_policy="current_stream",
                    description=f"High #{i}",
                    priority="high",
                    created_at=t0 + timedelta(seconds=i),
                )
            )
            assert added is not None
            high_ids.append(added.watch_id)

        # Incoming LOW and NORMAL items MUST be rejected — ZERO high items evicted or tombstoned!
        rejected_low = await agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description="Low newcomer",
                priority="low",
                created_at=t0 + timedelta(seconds=10),
            )
        )
        rejected_norm = await agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description="Normal newcomer",
                priority="normal",
                created_at=t0 + timedelta(seconds=11),
            )
        )
        assert rejected_low is None
        assert rejected_norm is None
        assert {w.watch_id for w in agenda.active_agenda(now=t0).items} == set(high_ids)

        # Verify rejected items were NOT persisted to SQLite and zero high items tombstoned
        async with store.read_conn.execute(
            "SELECT COUNT(*) FROM watch_items WHERE tombstoned_at IS NULL"
        ) as cur:
            assert (await cur.fetchone())[0] == 4

        # Remove two high items and test deterministic tie-breaking among LOW items
        removed = await agenda.remove_watch_item(high_ids[0])
        assert removed is not None
        await agenda.remove_watch_item(high_ids[1])

        # Add two LOW items where UUID order would contradict expiry/created_at order!
        low_soon_exp = WatchItem(
            watch_id=UUID("ffffffff-ffff-4fff-8fff-ffffffffffff"),
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="Low soonest expiry (high UUID)",
            priority="low",
            expires_at=t0 + timedelta(minutes=5),
            created_at=t0 + timedelta(seconds=50),
        )
        low_later_exp = WatchItem(
            watch_id=UUID("00000000-0000-4000-8000-000000000001"),
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="Low later expiry (tiny UUID)",
            priority="low",
            expires_at=t0 + timedelta(minutes=60),
            created_at=t0 + timedelta(seconds=10),
        )
        assert await agenda.add_watch_item(low_soon_exp) is not None
        assert await agenda.add_watch_item(low_later_exp) is not None

        # Adding a NORMAL item must evict `low_soon_exp` (soonest expires_at), NOT `low_later_exp`!
        norm_in = await agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description="Normal replacing soonest-expiring low",
                priority="normal",
                created_at=t0 + timedelta(seconds=60),
            )
        )
        assert norm_in is not None
        active_ids = {w.watch_id for w in agenda.active_agenda(now=t0).items}
        assert low_soon_exp.watch_id not in active_ids
        assert low_later_exp.watch_id in active_ids
        assert norm_in.watch_id in active_ids

        # Test created_at tie-break (both expires_at=None, older item has LARGER UUID)
        await agenda.remove_watch_item(low_later_exp.watch_id)
        await agenda.remove_watch_item(norm_in.watch_id)

        old_big_uuid = WatchItem(
            watch_id=UUID("eeeeeeee-eeee-4eee-8eee-eeeeeeeeeeee"),
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="Older normal (big UUID)",
            priority="normal",
            expires_at=None,
            created_at=t0 + timedelta(seconds=1),
        )
        new_small_uuid = WatchItem(
            watch_id=UUID("00000000-0000-4000-8000-000000000002"),
            owner_person_id="alice",
            visibility_scope="household",
            delivery_policy="current_stream",
            description="Newer normal (small UUID)",
            priority="normal",
            expires_at=None,
            created_at=t0 + timedelta(seconds=100),
        )
        assert await agenda.add_watch_item(old_big_uuid) is not None
        assert await agenda.add_watch_item(new_small_uuid) is not None

        # Adding a HIGH item must evict `old_big_uuid` (oldest created_at), keeping `new_small_uuid`
        high_new = await agenda.add_watch_item(
            WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description="High displacing oldest normal",
                priority="high",
            )
        )
        assert high_new is not None
        assert high_new.created_at is not None  # created_at auto-stamped!
        active_ids2 = {w.watch_id for w in agenda.active_agenda(now=t0).items}
        assert old_big_uuid.watch_id not in active_ids2
        assert new_small_uuid.watch_id in active_ids2
        assert high_new.watch_id in active_ids2


async def test_m9_agenda_concurrent_adds_serialized_under_lock(tmp_path: Path) -> None:
    t0 = utc_now()
    async with SqliteCognitiveStore(tmp_path / "agenda_concurrent.db") as store:
        agenda = AttentionAgendaManager(store, max_items=12)

        # Launch 30 concurrent watch additions: 8 high, 11 normal, 11 low
        items: list[WatchItem] = []
        high_ids: set[UUID] = set()
        for i in range(8):
            w = WatchItem(
                owner_person_id="alice",
                visibility_scope="household",
                delivery_policy="current_stream",
                description=f"High concurrent #{i}",
                priority="high",
                created_at=t0 + timedelta(milliseconds=i),
            )
            items.append(w)
            high_ids.add(w.watch_id)
        for i in range(11):
            items.append(
                WatchItem(
                    owner_person_id="alice",
                    visibility_scope="household",
                    delivery_policy="current_stream",
                    description=f"Normal concurrent #{i}",
                    priority="normal",
                    created_at=t0 + timedelta(milliseconds=100 + i),
                )
            )
        for i in range(11):
            items.append(
                WatchItem(
                    owner_person_id="alice",
                    visibility_scope="household",
                    delivery_policy="current_stream",
                    description=f"Low concurrent #{i}",
                    priority="low",
                    created_at=t0 + timedelta(milliseconds=200 + i),
                )
            )

        await asyncio.gather(*(agenda.add_watch_item(w) for w in items))

        active = agenda.active_agenda(now=t0)
        assert len(active.items) == 12
        active_ids = {w.watch_id for w in active.items}
        # All 8 high-priority items MUST survive and remaining 4 MUST be normal (zero low)!
        assert high_ids.issubset(active_ids)
        assert sum(1 for w in active.items if w.priority == "high") == 8
        assert sum(1 for w in active.items if w.priority == "normal") == 4
        assert sum(1 for w in active.items if w.priority == "low") == 0

        # SQLite active (non-tombstoned) row count matches cap <= 12
        async with store.read_conn.execute(
            "SELECT COUNT(*) FROM watch_items WHERE tombstoned_at IS NULL"
        ) as cur:
            assert (await cur.fetchone())[0] == 12
