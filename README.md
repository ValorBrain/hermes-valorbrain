# ValorBrain for Hermes Agent

A memory that your team's agents share. What someone decided yesterday in Claude Code, Hermes answers today, with who decided it, when, and what was turned down.

![A question about a price, answered by Hermes with who decided it, when and why](docs/banner.png)

This is a memory provider for [Hermes Agent](https://github.com/NousResearch/hermes-agent) 0.22 or newer. It is made by Valor Digital, the company behind [ValorBrain](https://valorbrain.si/).

## Install

```bash
hermes plugins install valorbrain
hermes memory setup
```

If your catalog does not have it yet, `hermes plugins install ValorBrain/hermes-valorbrain` installs it from GitHub.

In the setup, choose `valorbrain`, then one of two memories:

- **demo**: a read-only memory of a made-up company. No account and no token. Start a session and ask *What is still missing in the customer import of Example Stores?*
- **workspace**: the memory of your team. It asks for a token.

### Getting a token

1. [Create an account](https://valorbrain.valor.digital/auth/register?utm_source=hermes&utm_medium=plugin). The plan for one person is free and asks for no card.
2. Open [Settings, MCP tokens](https://valorbrain.valor.digital/settings/mcp-tokens), create a token and copy it.
3. Paste it into `hermes memory setup`, or into the ValorBrain panel of the Desktop app.

From a terminal, with no browser, this creates a workspace and prints its token as `mcp_token`:

```bash
npx -y @valorbrain/cli@latest init --agent --agent-caller hermes --json
```

That workspace lasts 30 days. To keep it, link it to your e-mail with `npx -y @valorbrain/cli@latest init --email you@example.com`.

## What it does

**Before each answer**, it looks up the message and adds the decisions and dated facts that relate to it. A message about something else gets nothing added. The first message of a session also brings the work that was handed to this agent and still waits. If the memory does not answer in about 4 seconds, the message goes on without it.

**Six tools** let the agent search and write:

| Tool | What it does |
|---|---|
| `valorbrain_search` | Searches decisions, facts, lessons and handoffs by meaning and by keyword |
| `valorbrain_open` | Opens one entry whole |
| `valorbrain_facts_on` | Lists the value each fact had on a date, such as what a plan cost last October |
| `valorbrain_record_fact` | Records a fact and the day it became true. Earlier values stay in the history |
| `valorbrain_save` | Saves a decision with its reasons, a lesson, a problem, a milestone or a note |
| `valorbrain_handoff` | Passes unfinished work to a person or an agent, lists what waits, closes what is done |

The same workspace answers in Claude Code, Codex, Cursor, Gemini CLI and any other MCP client.

## What leaves your machine

- **The text of each message**, up to 4,000 characters, goes to `mcpbrain.valor.digital` to look for related memory. The `recall` setting turns this off: then nothing is sent until the agent uses a tool.
- **What the agent passes to a tool.** Saved entries can be read by everyone in the workspace, and the text of a search can stay in the workspace's search log.
- **The name of the Hermes agent**, so entries are signed, and whether the run is scheduled.

Replies, tool output, files and Hermes's own `MEMORY.md` and `USER.md` are not sent. There is no telemetry, no background process and no self-update. In the demo, only what the agent searches goes to `demo.valorbrain.si`, with no account attached.

Whoever can talk to this agent can ask about the memory. For a bot that people outside the team can reach, use a separate workspace that holds only what you want to show.

## Settings

They are in the ValorBrain panel of the Desktop app and in `$HERMES_HOME/valorbrain/config.json`:

| Setting | Values | Default |
|---|---|---|
| `memory` | `workspace`, `demo` | `workspace` |
| `recall` | `on`, `off` | `on` |

`hermes memory setup` asks for the memory and the token. Hermes keeps the token with your other keys, as `VALORBRAIN_MCP_TOKEN`.

If you set Hermes up with `npx @valorbrain/connect`, another version of this plugin is already there under the same name. To change to this one, run `npx -y @valorbrain/connect@latest --harness hermes --remove`, then `hermes plugins install valorbrain --force`.

To stop using it, run `hermes memory setup` and choose `Built-in only`. Your workspace keeps its entries.

## Development

The tests need Hermes Agent, and talk to a server of their own:

```bash
git clone --depth 1 https://github.com/NousResearch/hermes-agent
uv venv --python 3.14 && uv pip install -e ./hermes-agent pytest
.venv/bin/python -m pytest
```

Questions and problems: [open an issue](https://github.com/ValorBrain/hermes-valorbrain/issues). MIT license.
