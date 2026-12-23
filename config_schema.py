"""ValorBrain's settings in the Hermes Desktop and dashboard. Values go to $HERMES_HOME/valorbrain/config.json."""

from plugins.memory.config_schema import (
    KIND_SECRET,
    KIND_SELECT,
    ProviderConfigSchema,
    ProviderField,
    ProviderFieldOption,
)

CONFIG_SCHEMA = ProviderConfigSchema(
    name="valorbrain",
    label="ValorBrain",
    docs_url="https://github.com/ValorBrain/hermes-valorbrain#readme",
    fields=(
        ProviderField(
            key="memory",
            label="Memory",
            kind=KIND_SELECT,
            default="workspace",
            description="The demo needs no account and has made-up data.",
            options=(
                ProviderFieldOption("workspace", "Your workspace", "The memory of your team, with your token"),
                ProviderFieldOption("demo", "Demo", "Read-only memory of a made-up company"),
            ),
            inline=True,
        ),
        ProviderField(
            key="token",
            label="Token",
            kind=KIND_SECRET,
            env_key="VALORBRAIN_MCP_TOKEN",
            placeholder="vbm_...",
            description="From valorbrain.valor.digital/settings/mcp-tokens. The demo does not use it.",
            inline=True,
        ),
        ProviderField(
            key="recall",
            label="Memory with each message",
            kind=KIND_SELECT,
            default="on",
            description="Off: nothing is looked up until the agent uses a tool.",
            options=(
                ProviderFieldOption("on", "On"),
                ProviderFieldOption("off", "Off"),
            ),
            inline=True,
        ),
    ),
)
