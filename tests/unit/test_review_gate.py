"""Metadata-only tests for the maintainer merge gate."""

from __future__ import annotations

import runpy
from pathlib import Path

import pytest

gate = runpy.run_path(str(Path(__file__).resolve().parents[2] / "scripts/review_gate.py"))
evaluate = gate["evaluate"]
is_maintainer = gate["is_maintainer"]
SHA = "a" * 40
OTHER = "b" * 40


def pr(author="contributor", draft=False):
    return {"head": {"sha": SHA}, "user": {"login": author, "type": "User"}, "draft": draft}


def review(login, state="APPROVED", sha=SHA, hour=1, ident=1):
    return {
        "id": ident,
        "user": {"login": login, "type": "Bot" if login.endswith("[bot]") else "User"},
        "state": state,
        "commit_id": sha,
        "submitted_at": f"2026-12-25T{hour:02d}:00:00Z",
    }


def comment(login="Somilg11", body="/lgtm", hour=4, ident=4):
    return {
        "id": ident,
        "user": {"login": login, "type": "User"},
        "body": body,
        "updated_at": f"2026-12-25T{hour:02d}:00:00Z",
    }


def reviews():
    return [
        review("coderabbitai[bot]", hour=1),
        review("sourcery-ai[bot]", state="COMMENTED", hour=2, ident=2),
        review("Somilg11", hour=3, ident=3),
    ]


def test_contribution_requires_all_reviews_and_final_lgtm():
    assert evaluate(pr(), reviews(), [comment()])[0]


@pytest.mark.parametrize("missing", [0, 1, 2])
def test_no_missing_review_can_pass(missing):
    rs = reviews()
    del rs[missing]
    assert not evaluate(pr(), rs, [comment()])[0]


@pytest.mark.parametrize("stale", [0, 1, 2])
def test_reviews_must_be_for_current_head(stale):
    rs = reviews()
    rs[stale]["commit_id"] = OTHER
    assert not evaluate(pr(), rs, [comment()])[0]


def test_code_rabbit_comment_is_not_approval():
    rs = reviews()
    rs[0]["state"] = "COMMENTED"
    assert not evaluate(pr(), rs, [comment()])[0]


def test_bot_rejection_and_dismissed_owner_approval_block():
    rs = [*reviews(), review("coderabbitai[bot]", "CHANGES_REQUESTED", hour=5, ident=5)]
    assert not evaluate(pr(), rs, [comment(hour=6)])[0]
    rs = [*reviews(), review("Somilg11", "DISMISSED", hour=5, ident=6)]
    assert not evaluate(pr(), rs, [comment(hour=6)])[0]


def test_only_owner_can_sign_off_and_signoff_must_follow_reviews():
    assert not evaluate(pr(), reviews(), [comment(login="contributor")])[0]
    assert not evaluate(pr(), reviews(), [comment(hour=2)])[0]
    assert not evaluate(pr(), reviews(), [comment(body="not /lgtm")])[0]
    assert not evaluate(pr(), reviews(), [comment(), comment(body="/hold", hour=5)])[0]


def test_maintainer_authored_prs_are_exempt_from_review_gate():
    assert evaluate(pr(author="Somilg11"), [], [])[0]
    assert evaluate(pr(author="AnotherMaintainer"), [], [], {"somilg11", "anothermaintainer"})[0]
    assert not evaluate(pr(author="Contributor"), [], [], {"somilg11", "anothermaintainer"})[0]


def test_another_verified_maintainer_may_approve_and_sign_off():
    rs = [*reviews()[:2], review("AnotherMaintainer", hour=3, ident=3)]
    maintainers = {"somilg11", "anothermaintainer"}
    assert evaluate(pr(), rs, [comment(login="AnotherMaintainer")], maintainers)[0]
    assert not evaluate(pr(), rs, [comment(login="Somilg11")], maintainers)[0]
    assert not evaluate(pr(), rs, [comment(login="AnotherMaintainer")])[0]


def test_drafts_and_spoofed_bot_identity_do_not_pass():
    assert not evaluate(pr(draft=True), reviews(), [comment()])[0]
    rs = reviews()
    rs[0]["user"]["type"] = "User"
    assert not evaluate(pr(), rs, [comment()])[0]


def test_write_access_alone_is_not_a_maintainer_role():
    assert is_maintainer({"permission": "admin", "role_name": "admin"})
    assert is_maintainer({"permission": "write", "role_name": "maintain"})
    assert not is_maintainer({"permission": "write", "role_name": "write"})
    assert not is_maintainer({"permission": "read", "role_name": "triage"})
