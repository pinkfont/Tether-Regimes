"""Upload the built web page to the repo's `gh-pages` branch (GitHub Pages).

How: the site/ folder gets its own small, throwaway Git repo with a single
commit, which is force-pushed to `gh-pages`. So the branch always holds just
today's page (no history piling up), and the `main` branch and your working
files are never touched. It uses the same GitHub sign-in as a normal
`git push` from this computer.
"""

from __future__ import annotations

import os
import shutil
import stat
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SITE_DIR = ROOT / "site"
BRANCH = "gh-pages"


class PublishError(RuntimeError):
    pass


def _git(args: list[str], cwd: Path, timeout: int = 120) -> str:
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0")   # never hang waiting for a password
    try:
        out = subprocess.run(["git", *args], cwd=cwd, env=env, capture_output=True,
                             text=True, timeout=timeout)
    except FileNotFoundError:
        raise PublishError("Git is not installed or not on PATH.") from None
    except subprocess.TimeoutExpired:
        raise PublishError(f"git {args[0]} took too long (network or sign-in problem).") from None
    if out.returncode != 0:
        msg = (out.stderr or out.stdout).strip().splitlines()
        raise PublishError(f"git {args[0]} failed: {msg[-1] if msg else 'unknown error'}")
    return out.stdout.strip()


def _remove_readonly(func, path, _exc) -> None:
    os.chmod(path, stat.S_IWRITE)   # Git marks its object files read-only on Windows
    func(path)


def _clear_git_dir(path: Path) -> None:
    if path.exists():
        try:
            shutil.rmtree(path, onexc=_remove_readonly)      # Python 3.12+
        except TypeError:
            shutil.rmtree(path, onerror=_remove_readonly)    # older Pythons


def publish(site_dir: Path = SITE_DIR, message: str = "Update site",
            repo_root: Path = ROOT) -> str:
    """Force-push the contents of site_dir to the gh-pages branch. Returns the URL used."""
    if not (site_dir / "index.html").exists():
        raise PublishError(f"No index.html in {site_dir} - build the site first.")
    remote = _git(["remote", "get-url", "origin"], repo_root)
    name = _git(["config", "user.name"], repo_root)
    email = _git(["config", "user.email"], repo_root)
    _clear_git_dir(site_dir / ".git")
    _git(["init", "-q"], site_dir)
    _git(["checkout", "-q", "-b", BRANCH], site_dir)
    _git(["add", "-A"], site_dir)
    _git(["-c", f"user.name={name}", "-c", f"user.email={email}",
          "commit", "-q", "-m", message], site_dir)
    _git(["push", "-q", "--force", remote, f"{BRANCH}:{BRANCH}"], site_dir, timeout=180)
    return remote
