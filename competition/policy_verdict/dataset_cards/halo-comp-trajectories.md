---
language:
  - en
license: other
license_name: mixed-see-card
tags:
  - agent-trajectories
  - coding-agents
---

# Halo Competition Trajectories (`raun4k/halo-comp-trajectories`)

The coding-agent sessions behind **Apollo** ([`raun4k/gpt-oss-safeguard-20b-apollo`](https://huggingface.co/raun4k/gpt-oss-safeguard-20b-apollo)), our entry in the **White Circle Halo Competition** (`ft-gpt-oss` track). Writeup: https://huggingface.co/spaces/raun4k/apollo

## Contents

`trajectories.tar.gz` unpacks to:

| Folder | What it holds |
|---|---|
| `claude-code/` | Claude Code sessions, one `.jsonl` each, and the long tool outputs they saved (`<session>/tool-results/*.txt`) |
| `antigravity/` | Antigravity (Gemini) sessions, one `.jsonl` each |

Each line is one event: a user message, a model reply with its reasoning where the app logged it, a tool call or a tool result.

## What was removed

- API keys, tokens and personal email addresses, replaced by `[REDACTED:<kind>]`. The archive was then searched for every credential value the project used, and none was left.
- Paths of other projects on the same machine, replaced the same way.
- The apps' own records, such as request logs, settings and connector lists. They are not part of the conversation.

Sessions from other projects are not included. The last session ends where the archive was packed.

## Notes

The sessions quote moderation data, so they contain policy-violating text and prompt injections. Our own messages are Apache-2.0; model output, quoted policies and quoted datasets keep their owners' terms.
