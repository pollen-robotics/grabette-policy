"""The README and the simgen-author skill only cite `simgen` commands that exist (plan Task 13)."""
import re
from pathlib import Path

import click
import pytest

from grabette_simgen.cli import main

ROOT = Path(__file__).resolve().parents[3]          # repository root
DOCS = [ROOT / "libs/grabette-simgen/README.md", ROOT / ".claude/skills/simgen-author/SKILL.md"]
# `simgen <cmd> [<subcmd>]` inside code (fenced blocks and inline code); not "grabette-simgen"
CMD = re.compile(r"(?<![\w/-])simgen ([a-z][\w-]*)(?: ([a-z][\w-]*))?")


def _code(text: str) -> str:
    """Fenced code blocks (without their shell comments) and inline code spans of a Markdown text."""
    fenced = [re.sub(r"(^|\s)#.*", "", block) for block in re.findall(r"```[^\n]*\n(.*?)```", text, flags=re.S)]
    inline = re.findall(r"`([^`\n]+)`", re.sub(r"```.*?```", "", text, flags=re.S))
    return "\n".join(fenced + inline)


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_skill_commands_exist(doc: Path):
    cited = CMD.findall(_code(doc.read_text()))
    assert cited, f"{doc}: no `simgen <command>` found"
    for cmd, sub in cited:
        assert cmd in main.commands, f"{doc.name}: `simgen {cmd}` is not a simgen command"
        group = main.commands[cmd]
        if isinstance(group, click.Group):
            assert sub in group.commands, f"{doc.name}: `simgen {cmd} {sub}` is not a simgen command"
