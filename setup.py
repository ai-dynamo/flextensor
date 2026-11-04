# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate the PyPI description without changing the repository README."""

import re
from pathlib import Path
from urllib.parse import urlsplit

from packaging.version import Version
from setuptools import setup
from setuptools.command.egg_info import egg_info

# Match code/comments first so link-shaped examples are left untouched.
# Convert ordinary inline links; CI rejects any remaining relative destinations.
README_LINKS = re.compile(
    r"(?P<skip>"
    r"^ {0,3}(?P<fence>`{3,}|~{3,})[^\n]*\n[\s\S]*?(?:^ {0,3}(?P=fence)[`~]*[ \t]*(?:\n|$)|\Z)"
    r"|^(?: {4}|\t)[^\n]*(?:\n|$)"
    r"|<!--[\s\S]*?-->"
    r"|(?P<ticks>`+)(?!`)[\s\S]*?(?<!`)(?P=ticks)(?!`)"
    r"|\\.)"
    r"|(?P<prefix>!?\[(?:\\.|[^\[\]\\\n]|\[(?:\\.|[^\[\]\\\n])*\])*\]\([ \t]*)"
    r"(?P<target><[^>\n]+>|(?:\\.|[^\s()\\]|\([^()\n]*\))+)"
    r"(?=[ \t]*(?:\"[^\"\n]*\"|'[^'\n]*'|\([^()\n]*\))?[ \t]*\))",
    flags=re.MULTILINE,
)


def pypi_readme(text: str, version: str) -> str:
    """Expand inline relative links using the distribution version, preserving code."""
    parsed = Version(version)
    ref = "main" if parsed.is_devrelease or parsed.local or version == "0.0.0" else f"v{version}"

    def expand(match: re.Match[str]) -> str:
        if match.group("skip") is not None:
            return match.group()
        prefix, target = match.group("prefix", "target")
        # A link label can contain an image with its own destination.
        prefix = README_LINKS.sub(expand, prefix)
        enclosed = target.startswith("<") and target.endswith(">")
        destination = target[1:-1] if enclosed else target
        url = urlsplit(destination)
        if url.scheme or url.netloc or destination.startswith("#"):
            return prefix + target
        path = destination.removeprefix("./").lstrip("/")
        if prefix.startswith("!"):
            absolute = f"https://raw.githubusercontent.com/ai-dynamo/flextensor/{ref}/{path}"
        else:
            kind = "tree" if url.path.endswith("/") else "blob"
            absolute = f"https://github.com/ai-dynamo/flextensor/{kind}/{ref}/{path}"
        return prefix + (f"<{absolute}>" if enclosed else absolute)

    return README_LINKS.sub(expand, text)


class PyPIReadmeEggInfo(egg_info):
    """Set the description after setuptools-scm has resolved the package version."""

    def run(self) -> None:
        self.distribution.metadata.long_description = pypi_readme(
            Path("README.md").read_text(encoding="utf-8"), self.distribution.get_version()
        )
        self.distribution.metadata.long_description_content_type = "text/markdown"
        super().run()


if __name__ == "__main__":
    setup(
        long_description=Path("README.md").read_text(encoding="utf-8"),
        long_description_content_type="text/markdown",
        cmdclass={"egg_info": PyPIReadmeEggInfo},
    )
