# GPT-6.3 Astra in GPTMock

Route `gpt-6.3-astra` through the existing OpenAI and Ollama text adapters. Keep the upstream ID intact, move system text into instructions, and map request-only `-fast` to the priority tier.

## Approaches

Use Codex discovery values for this ChatGPT backend: 272,000 tokens by default, 872,000 maximum. The public API's 1,050,000-token window describes a different endpoint. Report both Codex values as metadata without truncating requests.

The selected scope is fixed effort: `low`, `medium` (default), `high`, `xhigh`, `max`. Exposing the full Codex picker would require separate execution modes. Reject `ultra` and `persistent` rather than forwarding them as efforts or silently replacing them with `medium`. Preserve existing models and settings.

Sources: [OpenAI model page](https://developers.openai.com/api/docs/models/gpt-6.3-astra), [CLIProxyAPI registry and Codex catalog](https://github.com/router-for-me/CLIProxyAPI/tree/60c4f9a7395c20c140d244740a766158137efbae/internal/registry/models).
