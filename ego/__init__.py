"""ego — an experimental autonomous digital being.

The package is organised like a small nervous system:

* ``ego.mind``     — the cognitive architecture (drives, affect, memory, attention, deliberation)
* ``ego.actions``  — the body: what the being can do, the sandbox, and the permission gate
* ``ego.store``    — persistence (one SQLite file holds the whole life history)
* ``ego.llm``      — language-model backends used for verbal thought
* ``ego.server``   — the local observation window (web UI + API)
"""

__version__ = "0.1.0"
