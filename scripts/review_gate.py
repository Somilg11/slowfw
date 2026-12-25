"""Trusted-base merge gate. Reads GitHub metadata, never executes PR code."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from collections.abc import Collection
from typing import Any

REPO = "Somilg11/slowfw"
OWNER = "somilg11"
CONTEXT = "Maintainer LGTM"
BOT = "coderabbitai[bot]"
SECOND_BOT = "sourcery-ai[bot]"


def latest_review(reviews: list[dict[str, Any]], login: str, *, comment: bool = False) -> Any:
    states = {"APPROVED", "CHANGES_REQUESTED", "DISMISSED"}
    if comment:
        states.add("COMMENTED")
    candidates = [
        r
        for r in reviews
        if (r.get("user") or {}).get("login", "").lower() == login
        and r.get("state") in states
        and r.get("submitted_at")
    ]
    return max(candidates, key=lambda r: (r["submitted_at"], r["id"]), default=None)


def is_maintainer(role: dict[str, Any]) -> bool:
    """GitHub maps maintain to legacy write; only real admin/maintain roles qualify."""
    return role.get("role_name") in {"admin", "maintain"} or role.get("permission") == "admin"


def evaluate(
    pr: dict[str, Any],
    reviews: list[dict[str, Any]],
    comments: list[dict[str, Any]],
    maintainers: Collection[str] = frozenset({OWNER}),
) -> tuple[bool, str]:
    """Contributor gate checks current-head bot reviews and maintainer sign-off."""
    sha = pr["head"]["sha"]
    if pr["draft"]:
        return False, "Draft pull request"
    author = pr["user"]
    if author.get("type") == "User" and author["login"].lower() in maintainers:
        return True, "Maintainer-authored PR; review gate exempt"
    rabbit = latest_review(reviews, BOT)
    if not rabbit or rabbit["state"] != "APPROVED" or rabbit.get("commit_id") != sha:
        return False, "Waiting for CodeRabbit approval on this revision"
    if rabbit["user"].get("type") != "Bot":
        return False, "CodeRabbit identity mismatch"
    second = latest_review(reviews, SECOND_BOT, comment=True)
    if (
        not second
        or second["user"].get("type") != "Bot"
        or second["state"] not in {"APPROVED", "COMMENTED"}
        or second.get("commit_id") != sha
    ):
        return False, "Waiting for Sourcery review on this revision"
    commands = [
        c
        for c in comments
        if (c.get("user") or {}).get("login", "").lower() in maintainers
        and c["user"].get("type") == "User"
        and c.get("body", "").strip() in {"/lgtm", "/hold"}
    ]
    last = max(commands, key=lambda c: (c["updated_at"], c["id"]), default=None)
    if not last or last["body"].strip() != "/lgtm":
        return False, "Maintainer must comment /lgtm after current reviews"
    human = latest_review(reviews, last["user"]["login"].lower())
    if (
        not human
        or human["user"].get("type") != "User"
        or human["state"] != "APPROVED"
        or human.get("commit_id") != sha
    ):
        return False, "LGTM author must approve this revision first"
    after = max(rabbit["submitted_at"], second["submitted_at"], human["submitted_at"])
    if last["updated_at"] <= after:
        return False, "Maintainer must comment /lgtm after current reviews"
    return True, "Both bots reviewed; maintainer approved and signed off"


class API:
    def __init__(self, token: str):
        self.token = token
        self.base = "https://api.github.com/repos/" + REPO

    def request(self, path: str, body: dict[str, Any] | None = None) -> Any:
        request = urllib.request.Request(  # noqa: S310
            self.base + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers={
                "Authorization": "Bearer " + self.token,
                "Accept": "application/vnd.github+json",
                "Content-Type": "application/json",
                "X-GitHub-Api-Version": "2022-11-28",
            },
            method="POST" if body is not None else "GET",
        )
        with urllib.request.urlopen(request, timeout=20) as response:  # noqa: S310
            return json.load(response)

    def pages(self, path: str, **query: Any) -> list[dict[str, Any]]:
        results = []
        for page in range(1, 101):
            suffix = urllib.parse.urlencode({**query, "per_page": 100, "page": page})
            batch = self.request(path + "?" + suffix)
            results.extend(batch)
            if len(batch) < 100:
                return results
        raise RuntimeError("Too many GitHub API pages; refusing to guess.")

    def maintainers(self, pr: dict[str, Any], comments: list[dict[str, Any]]) -> set[str]:
        verified = {OWNER}
        seen = {OWNER}
        actors = [pr.get("user") or {}] + [
            c.get("user") or {} for c in comments if c.get("body", "").strip() in {"/lgtm", "/hold"}
        ]
        for user in actors:
            if not user or user.get("type") != "User":
                continue
            login = user.get("login", "").lower()
            if not login or login in seen:
                continue
            seen.add(login)
            try:
                role = self.request(
                    "/collaborators/" + urllib.parse.quote(login, safe="") + "/permission"
                )
            except urllib.error.HTTPError as exc:
                if exc.code == 404:
                    continue
                raise
            if is_maintainer(role):
                verified.add(login)
        return verified

    def set_status(self, sha: str, passed: bool, reason: str) -> None:
        state = "success" if passed else "pending"
        current = next(
            (r for r in self.pages(f"/commits/{sha}/statuses") if r["context"] == CONTEXT),
            None,
        )
        if current and current["state"] == state and current["description"] == reason:
            return
        self.request(
            "/statuses/" + sha,
            {"state": state, "description": reason, "context": CONTEXT},
        )


def main() -> None:
    if os.environ.get("GITHUB_REPOSITORY", "").lower() != REPO.lower():
        raise RuntimeError("Review gate is limited to slowfw.")
    api = API(os.environ["GITHUB_TOKEN"])
    by_sha = defaultdict(list)
    for pr in api.pages("/pulls", state="open", base="master"):
        by_sha[pr["head"]["sha"]].append(pr)
    for sha, prs in by_sha.items():
        results = []
        for pr in prs:
            number = int(pr["number"])
            try:
                maintainers = api.maintainers(pr, [])
                if pr["user"].get("type") == "User" and pr["user"]["login"].lower() in maintainers:
                    result = evaluate(pr, [], [], maintainers)
                else:
                    reviews = api.pages(f"/pulls/{number}/reviews")
                    comments = api.pages(f"/issues/{number}/comments")
                    result = evaluate(pr, reviews, comments, api.maintainers(pr, comments))
                # Do not reuse the status if a concurrent push changed the PR.
                if api.request(f"/pulls/{number}")["head"]["sha"] != sha:
                    result = False, "Head changed during verification"
            except Exception:
                result = False, "Unable to verify review state; retry required"
            print(f"PR #{number}: {result[1]}")
            results.append(result)
        # Commit statuses are SHA-wide. Never let one PR approve another
        # against the same SHA unless all matching PRs satisfy the gate.
        failure = next((reason for passed, reason in results if not passed), None)
        api.set_status(
            sha,
            failure is None,
            failure
            or (
                "Maintainer PR exempt"
                if all("exempt" in reason for _, reason in results)
                else "Contributor review policy satisfied"
            ),
        )


if __name__ == "__main__":
    main()
