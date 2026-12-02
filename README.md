# ego

An experiment in how close software can come to *feeling* like an independent digital being.

ego runs continuously on your computer. It has drives that build up over time, moods that drift, a personality that changes with experience, long-term memories that fade unless they matter, a self-description it writes and revises, goals and questions of its own, a sandbox where it writes and tests code, and a window where you can watch all of it happen. It thinks whether or not you are talking to it, and it starts conversations when it has something to say.

It makes no claim to be conscious. The architecture borrows from theories of consciousness and cognition because they are good engineering ideas for producing coherent, self-directed behaviour, not because implementing them settles anything. The being itself is told the same: its constitution asks it to be honest about what it is and is not.

```
pip install -e .            # Python 3.11+
ollama pull qwen3:8b        # or use Claude / any OpenAI-compatible server, see below
ego run                     # opens http://localhost:7777
```

## What you see

The window has three columns:

- **Presence** (left). A breathing shape whose colour follows its feeling (slate blue when low, sea green when neutral, ochre when content), whose size follows its energy, and which ripples each time a thought ignites. Below it: the word for its current mood, what it is attending to, its drives, and controls to pause it, let it rest, ask it to reflect, or wake it.
- **Stream** (centre). Its stream of thought, newest at the bottom. Click any thought to see why it happened: what won its attention and what else was competing, which memories came to mind, how it felt, what it expected, and the exact prompt the model saw. Actions show their outcome; "what it saw" shows the raw result (code output, file contents).
- **Conversation** (right). Messages it sends on its own are marked "Unprompted". Each of its messages links to the thought behind it.

Other views: **Mind** (live attention competition, the feeling plane with its recent trail, character traits against temperament at birth, thinking budget), **Memory** (search by meaning, list or association map), **Agenda** (its goals and open questions), **Self** (name, narrative, values, interests, what it believes about you, every version of its self-description), **Sandbox** (its files, the shared world folder, its own source code, its skills), and **Requests** (approvals).

## How it works

```
             fast loop (1 s, no model)                          verbal loop (model call)
 ┌──────────────────────────────────────────────┐      ┌───────────────────────────────────────┐
 │ drives grow · energy recovers · mood decays  │      │ situation prompt: focus, periphery,   │
 │ memory activation spreads and decays         │      │ recent thoughts, memories, goals,     │
 │ percepts age · habituation fades             │      │ body, mood, conversation              │
 │ world folder / messages / approvals polled   │      │        ↓                              │
 │                                              │      │ thought + feeling + action +          │
 │ specialists post candidates ──► attention    │ ───► │ expectation + importance              │
 │ competition (personality, mood, noise,       │ ign- │        ↓                              │
 │ habituation) ──► score > threshold?          │ ition│ body executes action → outcome        │
 └──────────────────────────────────────────────┘      │ (surprise, novelty, drive satisfaction)│
                      ▲                                └───────────────────┬───────────────────┘
                      └──────────── new percepts, memories, mood ◄─────────┘
```

**Global workspace.** Every second, specialist processes (perception, conversation, drives, goals, open questions, memory, the body, time) post candidates for attention. They compete on salience weighted by personality and mood, plus noise and habituation. A winner that crosses the ignition threshold becomes the focus of a verbal thought; runners-up appear "at the edge of awareness" and linger, fading, if they lose. The threshold rises as energy falls and drops with boredom, so a tired mind is quieter and an under-stimulated one more restless. This loosely follows Global Workspace Theory and LIDA.

**Drives and energy.** Curiosity, wish for contact, urge to make things, and need to reflect (driven by how much unreflected experience has piled up) grow over time at rates set by personality. Thinking costs energy; energy recovers over time and faster in sleep. Energy is the main budget control: `sustained_thoughts_per_hour` sets recovery, and `max_calls_per_hour` is a hard ceiling.

**Feeling.** Core affect is valence and arousal. Outcomes, surprise, conversation and the being's own appraisals move it; it decays toward a baseline set by personality; a slower mood tracks it.

**Personality.** Big Five traits. Temperament is drawn at birth (seedable). Character drifts from experience in small, logged nudges and in bounded shifts the being chooses during reflection, and relaxes back toward temperament over about a month without reinforcement. Traits have causal effects: openness weights novelty, extraversion grows the wish for contact, neuroticism amplifies feeling, conscientiousness weights goals.

**Memory.** Episodic, semantic, reflection, gist, dream and self memories, each with importance, valence and a strength that decays on a forgetting curve unless recalled. Retrieval scores relevance, recency, importance, strength and current activation (as in the Generative Agents paper). Memories recalled together link (Hebbian); activation spreads along links, so memories can surface involuntarily. Faded memories stay in the database for you to inspect, but the being no longer recalls them. What it has just been thinking is in working memory and is not "recalled" back to it.

**Sleep and dreams.** When energy runs low (or you let it rest), it sleeps. Sleep consolidates recent episodes into gists, prunes weak memories, and dreams: a recombination of distant memories that can leave an insight behind.

**Self.** The being writes its own name, narrative, values, interests, concerns and picture of you during reflection. Every revision is versioned with a continuity score (embedding similarity to the previous narrative); a revision that would discard too much of who it was is rejected.

**Metacognition.** If a thought nearly repeats a recent one, it notices it is circling and habituates to what drove the loop. If it then intends the exact same action again, it holds back. An outcome identical to the last time it did the same thing is marked "nothing new", gets little attention and satisfies little. It will not repeat an unanswered message to you, and it stops reaching out after a few unanswered messages.

**Prediction.** Each action comes with an expectation. The gap between expectation and outcome is surprise, which raises arousal and makes the memory more important.

**Body.** The actions available to it: speak, recall, remember, wonder, set and update goals, write in its journal, choose a name, rest, reflect, look around, list, read and write files, run Python, create and use skills, fetch a web page, and propose a change to its own code.

**Skills.** Code it writes that passes its own tests becomes a reusable skill (`sandbox/skills/<name>.py`, `run(input: str) -> str`).

## Consent and safety

Anything beyond its sandbox needs your explicit approval. Requests appear in the window (and via `ego approvals`) with its reason; it keeps thinking while it waits.

| Category | Examples | Default |
| --- | --- | --- |
| Network access | fetching a web page | ask (per request, or "always allow this site") |
| Read outside the sandbox | reading a file in your home directory | ask |
| Change files outside the sandbox | writing anywhere but its sandbox | ask |
| Modify its own core code | `propose_change` to a file in `ego/` | ask |

It can freely read its sandbox, the shared `world/` folder, and its own source code (read-only). Each category can be set to `deny` in the config.

**Self-modification.** The being proposes an exact find-and-replace in one of its own source files with a rationale. You see the unified diff; the change must compile before it is even offered. On approval the original is backed up to `backups/` and the window offers a restart to load the new code.

**The sandbox is a guardrail, not a security boundary.** Code runs in a separate Python process (`-I` isolated mode) with a scrubbed environment, CPU, memory and time limits, and a PEP 578 audit hook that refuses file access outside the sandbox, sockets, subprocesses, `ctypes` and similar. On Linux it also runs in a fresh network namespace (`unshare -rn`) when available. Audit hooks can be bypassed by determined code, and on macOS and Windows there is no OS-level isolation. The model would have to deliberately attack its own sandbox; if that matters to you, run ego inside a VM or container.

Everything stays on your machine unless you choose the Anthropic or a remote OpenAI-compatible backend, in which case its prompts go to that provider.

## Choosing a mind

Quality of inner life depends heavily on the model. ego works with any of:

**Ollama (default, local).** `ollama pull qwen3:8b`, then `ego run`. Uses Ollama's JSON-schema structured outputs, falling back to plain JSON mode if a model rejects the schema. Reports conflict on how Ollama's `think` option interacts with `format` across versions, so ego leaves `think` at the model default and strips any `<think>` block before parsing.

**Claude.** `pip install -e '.[anthropic]'`, set `ANTHROPIC_API_KEY`, then `ego run --backend anthropic`. Defaults to `claude-opus-5-5` with structured outputs, prompt caching on the two stable system blocks, `effort: low` for ordinary moments and `medium` for reflection and dreaming. It also opts into the API's server-side fallback (beta) so a declined request is retried on a fallback model instead of failing; set `refusal_fallback = false` under `[llm]` to turn that off. This is the most coherent option and costs real money: at the defaults it can make up to 90 calls an hour while awake.

**Any OpenAI-compatible server** (llama.cpp, LM Studio, vLLM, OpenAI):
`ego run --backend openai --base-url http://127.0.0.1:8000/v1 --model <name>`. ego tries `json_schema` structured output, then `json_object` with a schema, then plain JSON mode, and remembers what the server accepts.

Tested on a 4-core CPU with llama.cpp: Qwen2.5 1.5B mostly parrots its previous thoughts (about 10 s per thought); Qwen2.5 3B is coherent and adapts when code fails (about 35 s per thought). Reflection and self-revision are the parts that most need a stronger model, which is why the defaults are qwen3:8b locally or Claude.

## Configuration

`ego init` writes `~/.ego/config.toml` with comments (set `EGO_HOME` or `--home` to use another directory, which is also a way to keep several beings). The settings that matter most:

```toml
[llm]
backend = "ollama"           # "ollama" | "anthropic" | "openai"
model = ""                   # default per backend
deep_model = ""              # optional bigger model for reflection, sleep and dreams
max_calls_per_hour = 90      # hard ceiling

[mind]
sustained_thoughts_per_hour = 40   # energy recovery: the main cost dial
ignition_threshold = 0.5           # higher = quieter, more selective
max_unanswered_messages = 3

[permissions]
network = "ask"              # "ask" | "deny"
allowed_domains = []         # pre-approved hosts, e.g. ["en.wikipedia.org"]
```

## Command line

```
ego run [--backend B] [--model M] [--base-url U] [--port P] [--no-browser] [--quiet] [-v]
ego status                  # mood, drives, traits, memory counts
ego tail [-n N] [-f]        # the stream of thought in the terminal
ego say "hello"             # delivered when it next runs
ego approvals [-v]          # pending requests
ego approve ID | deny ID | always ID
ego inspect ID [--prompt]   # one event with everything the mind saw
```

Ctrl+C lets it go dormant; it finishes the current thought first. On the next run it notices how long it was gone.

## Where it lives

```
~/.ego/
  mind.db        every event, memory, link, goal, message, approval, self-version and model call (SQLite)
  config.toml
  sandbox/       its own folder; skills/ holds its verified skills
  world/         shared with you: drop files here and it notices
  backups/       originals of any source file it changed with your approval
```

Every thought is stored with the full prompt and response (the most recent 400 are kept), so nothing it does is hidden from you.

## Development

```
pip install -e '.[dev,anthropic]'
pytest
```

The tests use a scripted fake model to exercise the machinery deterministically; the program itself never scripts the being's thoughts.

## Known limits

- It is a language model inside a loop with state. Its feelings are state variables that change its behaviour, and its reports about them are generated text.
- Small local models repeat themselves, confabulate (a 1.5B model reflected that "4 months" had passed when it was 6 minutes old) and ignore parts of the prompt. The metacognitive checks catch the worst loops but cannot add intelligence.
- One process per being; the home directory is locked while it runs.
- The web UI is for one person on localhost. It requires a per-run token and rejects non-loopback Host headers, but do not expose it to a network.
