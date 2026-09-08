"""Build shim so the PyPI project page renders.

pyproject.toml is the source of truth for this package's metadata; nothing here
duplicates it. The one thing it cannot express is that PyPI serves the README
*outside* the repository, so every relative link in it --- assets/teaser.png,
examples/, NOTICE --- resolves to nothing on the project page. Images in
particular just show as broken.

So the long description is rewritten at build time to point at raw.githubusercontent
for files and at the repo tree for directories. The README itself keeps its
relative links, which is what makes it correct on GitHub and in a local checkout.

Nothing else about the build changes: setuptools reads everything else from
pyproject.toml as usual.
"""

from __future__ import annotations

import re
from pathlib import Path

from setuptools import setup

REPO = "https://github.com/sdoerrich97/colorist"
_HERE = Path(__file__).parent

_IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp")


def _absolute_links(markdown: str) -> str:
    """Point every relative markdown link at GitHub.

    Three different URL forms, because GitHub serves three different things:
    an image has to come from /raw/ or it renders as GitHub's HTML page instead
    of a picture; a directory needs /tree/; and a text file reads better as
    /blob/, which shows it, than as /raw/, which downloads it.
    """

    def repl(match: re.Match[str]) -> str:
        target = match.group(1)
        if target.startswith(("http://", "https://", "#", "mailto:")):
            return match.group(0)
        if target.endswith("/"):
            kind = "tree"
        elif target.lower().endswith(_IMAGE_SUFFIXES):
            kind = "raw"
        else:
            kind = "blob"
        return f"]({REPO}/{kind}/main/{target.rstrip('/')})"

    return re.sub(r"\]\(([^)\s]+)\)", repl, markdown)


setup(long_description=_absolute_links((_HERE / "README.md").read_text(encoding="utf-8")),
      long_description_content_type="text/markdown")
