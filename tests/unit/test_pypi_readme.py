# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the build-time README conversion without importing FlexTensor."""

import runpy
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[2]
_BUILD = runpy.run_path(str(_ROOT / "setup.py"))
pypi_readme = _BUILD["pypi_readme"]


@pytest.mark.parametrize("version", ["0.6.0", "0.6.0rc1", "0.6.0.post1"])
def test_release_links_keep_paths_fragments_and_titles(version: str) -> None:
    text = (
        '[guide](./docs/guide.md#section "Guide title")\n[example](examples/demo/)\n[parentheses](docs/guide(v2).md)\n'
    )
    assert pypi_readme(text, version) == (
        f'[guide](https://github.com/ai-dynamo/flextensor/blob/v{version}/docs/guide.md#section "Guide title")\n'
        f"[example](https://github.com/ai-dynamo/flextensor/tree/v{version}/examples/demo/)\n"
        f"[parentheses](https://github.com/ai-dynamo/flextensor/blob/v{version}/docs/guide(v2).md)\n"
    )


@pytest.mark.parametrize("version", ["0.6.0.dev1+g1234567", "0.6.0+local", "0.0.0"])
def test_development_builds_use_main(version: str) -> None:
    text = "[guide](docs/guide.md)\n"
    assert "https://github.com/ai-dynamo/flextensor/blob/main/docs/guide.md" in pypi_readme(text, version)


def test_external_links_and_same_page_anchors_are_preserved() -> None:
    text = "Description.\n[site](https://example.com/)\n[email](mailto:hello@example.com)\n[heading](#overview)\n"
    assert pypi_readme(text, "0.6.0") == text


def test_images_use_raw_content() -> None:
    text = "![logo](docs/logo.svg)\n[logo source](docs/logo.svg)\n"
    assert pypi_readme(text, "0.6.0") == (
        "![logo](https://raw.githubusercontent.com/ai-dynamo/flextensor/v0.6.0/docs/logo.svg)\n"
        "[logo source](https://github.com/ai-dynamo/flextensor/blob/v0.6.0/docs/logo.svg)\n"
    )


@pytest.mark.parametrize(
    ("source", "expected_source"),
    [
        ("docs/badge.svg", "https://raw.githubusercontent.com/ai-dynamo/flextensor/v0.6.0/docs/badge.svg"),
        ("https://example.com/badge.svg", "https://example.com/badge.svg"),
    ],
)
@pytest.mark.parametrize(
    ("target", "expected_target"),
    [
        ("docs/ci.md", "https://github.com/ai-dynamo/flextensor/blob/v0.6.0/docs/ci.md"),
        ("https://example.com/ci", "https://example.com/ci"),
        ("#ci", "#ci"),
    ],
)
def test_linked_image_converts_image_and_link_independently(
    source: str, expected_source: str, target: str, expected_target: str
) -> None:
    assert pypi_readme(f"[![CI]({source})]({target})", "0.6.0") == (f"[![CI]({expected_source})]({expected_target})")


def test_angle_brackets_root_paths_and_spaces_are_preserved() -> None:
    text = '[guide](</docs/my guide.md#section> "Guide")\n'
    assert pypi_readme(text, "0.6.0") == (
        '[guide](<https://github.com/ai-dynamo/flextensor/blob/v0.6.0/docs/my guide.md#section> "Guide")\n'
    )


@pytest.mark.parametrize(
    "example",
    [
        "`[sample](relative.md)`",
        "`[![CI](docs/badge.svg)](docs/ci.md)`",
        "``[sample](relative.md) `with backticks` ``",
        "```markdown\n[sample](relative.md)\n```",
        "```markdown\n[![CI](docs/badge.svg)](docs/ci.md)\n```",
        "~~~~markdown\n[sample](relative.md)\n~~~~",
        "    [sample](relative.md)",
        "\t[sample](relative.md)",
        "<!-- [sample](relative.md) -->",
        r"\[sample](relative.md)",
    ],
)
def test_code_comments_and_escaped_links_are_preserved(example: str) -> None:
    text = example + "\n\n[guide](docs/guide.md)\n"
    assert pypi_readme(text, "0.6.0") == (
        example + "\n\n[guide](https://github.com/ai-dynamo/flextensor/blob/v0.6.0/docs/guide.md)\n"
    )


def test_repository_readme_preserves_content() -> None:
    text = (_ROOT / "README.md").read_text(encoding="utf-8")
    converted = pypi_readme(text, "0.6.0")
    restored = converted.replace("https://github.com/ai-dynamo/flextensor/blob/v0.6.0/", "").replace(
        "https://github.com/ai-dynamo/flextensor/tree/v0.6.0/", ""
    )
    assert restored == text
