"""The web page builds correctly and publishing replaces the gh-pages branch."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_no_lookahead import fake_prices  # noqa: E402
from tether import live  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.model import fit_hmm, observations  # noqa: E402
from tether.publish import publish  # noqa: E402
from tether.site import build_site  # noqa: E402
from tether.walkforward import forward_filter  # noqa: E402


@pytest.fixture()
def built_site(tmp_path, monkeypatch):
    monkeypatch.setattr(live, "MODEL_FILE", tmp_path / "model.json")
    monkeypatch.setattr(live, "HISTORY_FILE", tmp_path / "history.csv")
    f = build_features(fake_prices())
    X = observations(f)
    end = f.index.get_loc(pd.Timestamp("2004-06-30"))
    model = fit_hmm(X[:end + 1], n_states=3, n_starts=2)
    live.save_model(model, f.index[end])
    hist = pd.DataFrame(forward_filter(X, model), index=f.index, columns=model.moods)
    live.save_history(hist)
    out = tmp_path / "site"
    build_site(f, hist, out)
    return out, hist


def test_page_has_todays_mood_and_one_year_of_data(built_site):
    out, hist = built_site
    page = (out / "index.html").read_text(encoding="utf-8")
    data = json.loads(page.split('<script id="data" type="application/json">')[1].split("</script>")[0])
    assert data["date_iso"] == hist.index[-1].strftime("%Y-%m-%d")
    assert data["mood"] in {"calm", "normal", "stressed"}
    assert 240 <= len(data["series"]) <= 265           # one year of trading days, not all history
    assert (out / "regimes.png").stat().st_size > 10_000
    assert (out / ".nojekyll").exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="git not installed")
def test_publish_force_pushes_a_single_commit(built_site, tmp_path):
    out, _ = built_site
    bare = tmp_path / "remote.git"
    repo = tmp_path / "repo"
    run = lambda *a, cwd=tmp_path: subprocess.run(a, cwd=cwd, check=True, capture_output=True)  # noqa: E731
    run("git", "init", "-q", "--bare", str(bare))
    run("git", "init", "-q", str(repo))
    run("git", "remote", "add", "origin", str(bare), cwd=repo)
    run("git", "config", "user.name", "Test", cwd=repo)
    run("git", "config", "user.email", "test@example.com", cwd=repo)
    publish(out, "first", repo_root=repo)
    publish(out, "second", repo_root=repo)          # runs again over the old .git folder
    log = subprocess.run(["git", "log", "--oneline", "gh-pages"], cwd=bare,
                         capture_output=True, text=True, check=True).stdout.strip().splitlines()
    files = subprocess.run(["git", "ls-tree", "--name-only", "gh-pages"], cwd=bare,
                           capture_output=True, text=True, check=True).stdout.split()
    assert len(log) == 1 and log[0].endswith("second")
    assert {"index.html", "regimes.png", ".nojekyll"} <= set(files)
