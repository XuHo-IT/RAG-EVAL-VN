"""Branch protection for `main`, kept in the repo instead of only in the Settings UI.

    python .github/apply_protection.py            # show current vs intended
    python .github/apply_protection.py --apply

Standard library only. Needs the GitHub CLI authenticated with the `repo`
scope: gh auth login
"""

from __future__ import annotations

import json
import subprocess
import sys

APPLY = "--apply" in sys.argv

# The rules, and why each one is set this way. A protection config nobody
# understands gets switched off the first time it is inconvenient.
RULES = {
    # Every CI job must be green. These names come from the `name:` field in
    # ci.yml — rename a job there and it silently stops being required, so the
    # two have to change together.
    "required_status_checks": {
        # strict:false = a PR does NOT have to be rebased onto the newest main
        # before merging. With several Dependabot PRs open at once, strict:true
        # makes every merge invalidate all the others and starts a rebase storm
        # for no real safety gain on a project this size.
        "strict": False,
        "contexts": ["Lint and test (Python 3.10)", "Lint and test (Python 3.12)"],
    },

    # A pull request is required. Zero approvals is deliberate: this is a
    # solo-maintained repo, and requiring an approval a solo maintainer cannot
    # give themselves would mean nothing could ever merge, including
    # Dependabot's security bumps. The value here is "changes arrive as
    # reviewable PRs with CI green", not gatekeeping.
    "required_pull_request_reviews": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews": True,
        "require_code_owner_reviews": False,
    },

    # False = the owner can still push directly in an emergency. Honest
    # trade-off: it weakens the rule, but locking the only maintainer out of
    # their own main branch when CI is broken is worse. Flip to true if the
    # project gains co-maintainers.
    "enforce_admins": False,

    "restrictions": None,  # no push allowlist - the PR requirement already gates it
    "required_linear_history": True,  # squash/rebase only; keeps history readable
    "required_conversation_resolution": True,  # no merging over an unanswered review comment
    "allow_force_pushes": False,  # history on main is not rewritable
    "allow_deletions": False,  # main cannot be deleted
    "block_creations": False,
    "lock_branch": False,
    "allow_fork_syncing": True,
}

GH_CANDIDATES = [
    "gh",
    r"C:/Program Files/GitHub CLI/gh.exe",
    r"C:/Program Files (x86)/GitHub CLI/gh.exe",
]


def gh_path() -> str:
    for candidate in GH_CANDIDATES:
        try:
            if subprocess.run([candidate, "--version"], capture_output=True).returncode == 0:
                return candidate
        except OSError:
            continue
    raise SystemExit("[protect] x GitHub CLI not found. Install it, then run: gh auth login")


GH = gh_path()


def run(args: list[str], *, as_json: bool = False, stdin: str | None = None):
    proc = subprocess.run([GH, *args], capture_output=True, text=True, input=stdin, encoding="utf-8")
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:400]
        raise SystemExit(f"[protect] x gh {' '.join(args[:3])} failed: {detail}")
    return json.loads(proc.stdout or "{}") if as_json else proc.stdout.strip()


def main() -> None:
    if subprocess.run([GH, "auth", "status"], capture_output=True).returncode != 0:
        raise SystemExit("[protect] x Not logged in. Run: gh auth login   (scopes: repo)")

    slug = run(["repo", "view", "--json", "nameWithOwner"], as_json=True)["nameWithOwner"]

    probe = subprocess.run(
        [GH, "api", f"repos/{slug}/branches/main/protection"], capture_output=True, text=True, encoding="utf-8"
    )
    current = None
    if probe.returncode == 0:
        try:
            current = json.loads(probe.stdout)
        except json.JSONDecodeError:
            pass

    print(f"[protect] {slug} - branch: main")
    if current is None:
        print("[protect]   current: NO PROTECTION")
    else:
        checks = len((current.get("required_status_checks") or {}).get("contexts") or [])
        print(
            f"[protect]   current: PR required={bool(current.get('required_pull_request_reviews'))}"
            f" - checks={checks}"
            f" - force-push={(current.get('allow_force_pushes') or {}).get('enabled')}"
            f" - linear={(current.get('required_linear_history') or {}).get('enabled')}"
        )
    print("[protect]   intended:")
    print("[protect]     pull request required, 0 approvals (solo maintainer)")
    print(f"[protect]     status checks: {', '.join(RULES['required_status_checks']['contexts'])}")
    print("[protect]     linear history, no force push, no deletion, resolve conversations")
    print("[protect]     admins exempt (emergency escape hatch)")

    if not APPLY:
        print("[protect] dry run - pass --apply to write it")
        return

    run(
        [
            "api", "-X", "PUT", f"repos/{slug}/branches/main/protection",
            "-H", "Accept: application/vnd.github+json", "--input", "-",
        ],
        stdin=json.dumps(RULES),
    )
    print(f"[protect] ok applied - https://github.com/{slug}/settings/branches")


if __name__ == "__main__":
    main()
