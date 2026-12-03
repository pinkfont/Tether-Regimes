"""Build the web page from the current mood history, and optionally publish it.

Run from the project root:
  python scripts/build_site.py            # build into site/ (open site/index.html to preview)
  python scripts/build_site.py --publish  # build and upload to GitHub Pages

The evening job (scripts/daily_alert.py) does the build + publish itself after
each new trading day, so this is only needed for previews or a manual refresh.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tether import live  # noqa: E402
from tether.data import load_prices  # noqa: E402
from tether.features import build_features  # noqa: E402
from tether.publish import SITE_DIR, PublishError, publish  # noqa: E402
from tether.site import build_site  # noqa: E402


def main() -> int:
    features = build_features(load_prices("^STI"))
    hist = live.load_history()
    page = build_site(features, hist, SITE_DIR)
    print(f"Built {page.relative_to(ROOT)} for {hist.index[-1].date()}.")
    if "--publish" in sys.argv:
        try:
            publish(SITE_DIR, f"Site for {hist.index[-1].date()}")
        except PublishError as e:
            print(f"Publishing failed: {e}")
            return 1
        print("Published to the gh-pages branch.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
