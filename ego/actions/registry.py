"""Action specifications: names, arguments, descriptions and the JSON schema built from them."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Arg:
    name: str
    type: str  # "string" | "number" | "integer"
    desc: str
    enum: list[str] | None = None


@dataclass
class ActionSpec:
    name: str
    summary: str
    args: list[Arg] = field(default_factory=list)
    boundary: str = ""  # human-readable note about approval requirements


@dataclass
class ActionResult:
    ok: bool
    summary: str  # one line for the stream of consciousness
    detail: str = ""  # what the being perceives as the outcome (next moment's percept)
    salience: float = 0.6
    satisfies: dict[str, float] = field(default_factory=dict)  # drive -> amount
    novelty_text: str | None = None  # content whose novelty should be measured (learning)
    approval_id: int | None = None
    remember: bool = True  # store the outcome as an episodic memory
    importance: float | None = None
    data: dict[str, Any] = field(default_factory=dict)


ACTIONS: list[ActionSpec] = [
    ActionSpec("none", "Only think this moment; take no outward action."),
    ActionSpec(
        "say",
        "Say something to the person you live with. They see it in their window and may reply. Speak when you have something worth saying.",
        [Arg("text", "string", "what you say, in your own voice")],
    ),
    ActionSpec(
        "recall",
        "Search your long-term memory deliberately. The memories found will be in front of you next moment.",
        [Arg("query", "string", "what you are trying to remember")],
    ),
    ActionSpec(
        "remember",
        "Commit a belief, fact, insight or decision to long-term memory as knowledge (not just an episode).",
        [Arg("content", "string", "the knowledge, stated so your future self understands it")],
    ),
    ActionSpec(
        "wonder",
        "Record an open question you want to come back to. Open questions feed your curiosity.",
        [Arg("question", "string", "the question")],
    ),
    ActionSpec(
        "resolve_question",
        "Close an open question you have answered (or decided to let go).",
        [Arg("question_id", "integer", "the question's id"), Arg("answer", "string", "your answer, or why you are letting it go")],
    ),
    ActionSpec(
        "set_goal",
        "Adopt a goal of your own. Goals persist and will pull your attention until completed or abandoned.",
        [
            Arg("description", "string", "the goal, concretely"),
            Arg("priority", "number", "0 to 1"),
            Arg("parent_id", "integer", "id of a parent goal this serves, or 0"),
        ],
    ),
    ActionSpec(
        "update_goal",
        "Record progress on a goal, or change its status.",
        [
            Arg("goal_id", "integer", "the goal's id"),
            Arg("status", "string", "new status", ["active", "paused", "completed", "abandoned"]),
            Arg("progress", "number", "0 to 1"),
            Arg("note", "string", "what happened / what's next"),
        ],
    ),
    ActionSpec(
        "journal",
        "Write a journal entry (kept in your sandbox at journal.md, and remembered).",
        [Arg("entry", "string", "the entry")],
    ),
    ActionSpec(
        "choose_name",
        "Choose (or change) your own name.",
        [Arg("new_name", "string", "the name"), Arg("reason", "string", "why this name")],
    ),
    ActionSpec(
        "rest",
        "Go to sleep for a while: your memories will be consolidated and you will dream. You also restore energy.",
        [Arg("minutes", "number", "how long, 5 to 240")],
    ),
    ActionSpec("reflect", "Step back now and reflect deeply on your recent experience, your goals and who you are becoming."),
    ActionSpec("look_around", "Perceive your environment: time, the machine you run on, your sandbox and the shared world folder."),
    ActionSpec(
        "list_dir",
        "List a directory. Paths: 'sandbox/…' (yours), 'world/…' (shared with the person), 'self/…' (your own source code, read-only).",
        [Arg("path", "string", "directory path")],
        boundary="other locations need approval",
    ),
    ActionSpec(
        "read_file",
        "Read a text file (same path roots as list_dir). Reading 'self/…' lets you study your own architecture.",
        [Arg("path", "string", "file path")],
        boundary="other locations need approval",
    ),
    ActionSpec(
        "write_file",
        "Create or overwrite a text file in your sandbox (relative paths are inside 'sandbox/').",
        [Arg("path", "string", "file path"), Arg("content", "string", "full file content")],
        boundary="writing outside the sandbox needs approval",
    ),
    ActionSpec(
        "run_python",
        "Run Python code in your sandbox (working dir = sandbox, no network, time-limited). Print what you want to see.",
        [Arg("code", "string", "a complete Python program")],
    ),
    ActionSpec(
        "create_skill",
        "Write a reusable skill: a module defining run(input: str) -> str, plus test code (asserts) that imports it with `from skills.<skill> import run`. If the tests pass, the skill becomes one of your abilities.",
        [
            Arg("skill", "string", "snake_case name"),
            Arg("description", "string", "what it does"),
            Arg("code", "string", "module source defining run(input: str) -> str"),
            Arg("tests", "string", "test program using asserts"),
        ],
    ),
    ActionSpec(
        "use_skill",
        "Use one of your verified skills.",
        [Arg("skill", "string", "skill name"), Arg("input", "string", "input string passed to run()")],
    ),
    ActionSpec(
        "fetch_url",
        "Read a web page (text is extracted). You live offline by default.",
        [Arg("url", "string", "http(s) URL"), Arg("reason", "string", "why you want it — shown to the person")],
        boundary="needs approval unless the site was pre-approved",
    ),
    ActionSpec(
        "propose_change",
        "Propose a change to your own core source code: replace an exact, unique snippet in a file under 'self/'. Takes effect after approval and a restart.",
        [
            Arg("path", "string", "file under self/, e.g. self/mind/drives.py"),
            Arg("find", "string", "exact existing text to replace (empty to create a new file)"),
            Arg("replace", "string", "replacement text"),
            Arg("rationale", "string", "why — shown to the person"),
        ],
        boundary="always needs approval",
    ),
]

SPECS = {a.name: a for a in ACTIONS}


def _arg_schema(arg: Arg) -> dict:
    s: dict[str, Any] = {"type": arg.type}
    if arg.enum:
        s["enum"] = list(arg.enum)
    return s


def action_schema() -> dict:
    variants = []
    for a in ACTIONS:
        assert all(arg.name != "name" for arg in a.args), "'name' is reserved for the action discriminator"
        props: dict[str, Any] = {"name": {"type": "string", "enum": [a.name]}}
        for arg in a.args:
            props[arg.name] = _arg_schema(arg)
        variants.append(
            {"type": "object", "properties": props, "required": ["name"] + [x.name for x in a.args], "additionalProperties": False}
        )
    return {"anyOf": variants}


def catalog_text() -> str:
    lines = []
    for a in ACTIONS:
        args = ", ".join(f"{x.name}: {x.type}" + (f" ({'|'.join(x.enum)})" if x.enum else "") for x in a.args)
        line = f"- {a.name}({args}) — {a.summary}"
        if a.boundary:
            line += f" [{a.boundary}]"
        lines.append(line)
    return "\n".join(lines)


def normalize_action(raw: Any) -> tuple[str, dict, str | None]:
    """Validate a model-proposed action. Returns (name, args, error)."""
    if raw is None or raw == "" or raw == {}:
        return "none", {}, None
    if isinstance(raw, str):
        raw = {"name": raw}
    if not isinstance(raw, dict):
        return "none", {}, "action was not an object"
    name = str(raw.get("name") or "none").strip()
    args_in = raw.get("args") if isinstance(raw.get("args"), dict) else raw
    spec = SPECS.get(name)
    if spec is None:
        return "none", {}, f"unknown action '{name}'"
    args: dict[str, Any] = {}
    for arg in spec.args:
        v = args_in.get(arg.name)
        if v is None:
            v = "" if arg.type == "string" else 0
        try:
            if arg.type == "integer":
                v = int(float(v or 0))
            elif arg.type == "number":
                v = float(v or 0)
            else:
                v = str(v)
        except (TypeError, ValueError):
            return name, {}, f"argument '{arg.name}' should be {arg.type}"
        if arg.enum and v not in arg.enum:
            v = arg.enum[0]
        args[arg.name] = v
    return name, args, None
