"""Push the About box (description, homepage, topics) and Discussions to GitHub.

    python .github/apply_about.py            # show what would change
    python .github/apply_about.py --apply    # actually change it

The About box, Discussions and topics are repo SETTINGS, not files, so they
cannot be version-controlled directly — nothing in git records what they are
meant to be, and a reset or a fork silently loses them. repo-about.json holds
the intended values and this script applies them in one command.

Standard library only, so it runs in the same bare environment as CI. Needs the
GitHub CLI authenticated with the `repo` scope: gh auth login
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CFG = json.loads((HERE / "repo-about.json").read_text(encoding="utf-8"))
APPLY = "--apply" in sys.argv

# gh installs per-user on Windows and is not always on PATH in a fresh shell.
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
    raise SystemExit("[about] x GitHub CLI not found. Install it, then run: gh auth login")


GH = gh_path()


def run(args: list[str], *, as_json: bool = False):
    proc = subprocess.run([GH, *args], capture_output=True, text=True, encoding="utf-8")
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()[:300]
        raise SystemExit(f"[about] x gh {args[0]} failed: {detail}")
    return json.loads(proc.stdout) if as_json else proc.stdout.strip()


def main() -> None:
    if subprocess.run([GH, "auth", "status"], capture_output=True).returncode != 0:
        raise SystemExit("[about] x Not logged in. Run: gh auth login   (scopes: repo)")

    repo = run(
        ["repo", "view", "--json", "nameWithOwner,description,homepageUrl,hasDiscussionsEnabled,repositoryTopics"],
        as_json=True,
    )
    slug = repo["nameWithOwner"]
    current = {
        "description": repo.get("description") or "",
        "homepage": repo.get("homepageUrl") or "",
        "discussions": bool(repo.get("hasDiscussionsEnabled")),
        "topics": sorted(t["name"] if isinstance(t, dict) else t for t in (repo.get("repositoryTopics") or [])),
    }
    wanted = {
        "description": CFG["description"],
        "homepage": CFG.get("homepage", ""),
        "discussions": True,
        "topics": sorted(CFG["topics"]),
    }

    print(f"[about] {slug}")
    print(f"[about]   description : {(current['description'][:60] + '...') if current['description'] else '(none)'}")
    print(f"[about]   homepage    : {current['homepage'] or '(none)'}")
    print(f"[about]   discussions : {current['discussions']}")
    print(f"[about]   topics      : {', '.join(current['topics']) or '(none)'}")

    changes = [key for key in wanted if current[key] != wanted[key]]
    if not changes:
        print("[about] ok already matches repo-about.json")
        return

    print(f"[about] would change: {', '.join(changes)}")
    if not APPLY:
        print("[about] dry run - pass --apply to write it")
        return

    if {"description", "homepage", "discussions"} & set(changes):
        args = [
            "api", "-X", "PATCH", f"repos/{slug}",
            "-f", f"description={wanted['description']}",
            "-F", "has_discussions=true",
        ]
        if wanted["homepage"]:
            args += ["-f", f"homepage={wanted['homepage']}"]
        run(args)
        print("[about] ok description + homepage + discussions")

    if "topics" in changes:
        # The topics endpoint replaces the whole list, so send the full set.
        args = ["api", "-X", "PUT", f"repos/{slug}/topics", "-H", "Accept: application/vnd.github+json"]
        for topic in CFG["topics"]:
            args += ["-f", f"names[]={topic}"]
        run(args)
        print(f"[about] ok {len(CFG['topics'])} topics")

    print(f"[about] done - https://github.com/{slug}")


if __name__ == "__main__":
    main()
