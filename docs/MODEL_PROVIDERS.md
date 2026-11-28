# Model providers and login methods

EasyICU's pi scientific engine sends model requests from the sandboxed runner through a host gateway: the gateway forwards Responses requests to a configured relay, or uses the `openai-codex` subscription bridge when no relay is set. The webapp's Pi Copilot has a separate model connection and account flow. Model-facing data and guard boundaries are described in [Data flow](DATA_FLOW.md) (the parallel data-flow document); the routing is implemented in [launch_pi.py:179](../tools/pi_engine/launch_pi.py#L179), [gateway_pi.py:482](../tools/pi_engine/gateway_pi.py#L482), [codex_bridge.mjs:16](../tools/pi_engine/codex_bridge.mjs#L16), and [pi_runner.mjs:136](../tools/pi_engine/pi_runner.mjs#L136).

## Selection in EasyICU

The table inventories the built-in provider IDs in the pi 1.6.0 package selected by [sandbox_pi.py:35](../tools/pi_engine/sandbox_pi.py#L35); login methods and API kinds describe **pi itself**. API-key environment names in the table are pi's names, not settings automatically consumed by EasyICU. OAuth describes a pi login flow, not necessarily a webapp login button. Package sources are `@earendil-works/pi-ai`'s `dist/providers/all.js`, individual `dist/providers/*.js`, `dist/env-api-keys.js`, and README in the selected node_modules directory.

For the scientific engine, select `--model` or `PI_ENGINE_MODEL` ([launch_pi.py:295](../tools/pi_engine/launch_pi.py#L295)); without a relay the bridge selects `openai-codex` and accepts `PI_ENGINE_AUTH_PATH` as an auth-store override ([codex_bridge.mjs:16](../tools/pi_engine/codex_bridge.mjs#L16)). Alternatively, set `PI_ENGINE_RELAY_BASE_URL` (fallback `C180_RELAY_BASE_URL`) and optionally `PI_ENGINE_RELAY_API_KEY` (fallback `C180_RELAY_API_KEY`) ([launch_pi.py:179](../tools/pi_engine/launch_pi.py#L179)). The relay URL must be HTTP(S), end in `/v1`, and accept streamed OpenAI Responses requests, including tools and usage; it may front a provider or a locally served open-weight model if that endpoint meets the gateway contract ([gateway_pi.py:245](../tools/pi_engine/gateway_pi.py#L245), [gateway_pi.py:529](../tools/pi_engine/gateway_pi.py#L529)). Configure provider credentials at that endpoint; pi's own environment keys are not forwarded as direct provider selection.

For Pi Copilot, **preset** below refers to [the webapp preset list](../src/easyicu/webserver/static/js/screens-guided-pi-provider.js#L52). The custom gateway accepts an endpoint, credential, model and one of `openai-completions`, `openai-responses`, `anthropic-messages`, or `google-generative-ai`. The corresponding environment settings are `EASYICU_PI_PROVIDER`, `EASYICU_PI_API_KEY`, `EASYICU_PI_BASE_URL`, `EASYICU_PI_MODEL`, and `EASYICU_PI_API` ([provider_config.py:76](../src/easyicu/webserver/pi_copilot/provider_config.py#L76), [provider_config.py:701](../src/easyicu/webserver/pi_copilot/provider_config.py#L701)). The preset and custom connection use the configured wire and credential; they do not automatically invoke pi's provider-specific cloud or OAuth flows. Endpoint compatibility and model availability depend on the service. **Custom / relay** means a compatible webapp endpoint or Responses relay as described above, not a direct pi provider selection.

| pi provider ID | pi login methods; built-in chat API kind | EasyICU selection |
|---|---|---|
| `amazon-bedrock` | AWS credentials or Bedrock bearer token; `bedrock-converse-stream` | Bedrock preset uses its OpenAI-compatible endpoint and API key; relay as above |
| `ant-ling` | `ANT_LING_API_KEY`; `openai-completions` | Custom / relay |
| `anthropic` | `ANTHROPIC_API_KEY`, `ANTHROPIC_AUTH_TOKEN`, `ANTHROPIC_OAUTH_TOKEN`, federation credentials, or Claude subscription OAuth; `anthropic-messages` | Anthropic API preset; relay as above |
| `azure` | `AZURE_OPENAI_API_KEY`; `azure-openai-responses`, `openai-completions` | Azure OpenAI preset; relay as above |
| `baseten` | `BASETEN_API_KEY`; `openai-completions` | Custom / relay |
| `cerebras` | `CEREBRAS_API_KEY`; `openai-completions` | Custom / relay |
| `cloudflare-ai-gateway` | `CLOUDFLARE_API_KEY`; `anthropic-messages`, `openai-completions`, `openai-responses` | Custom / relay |
| `cloudflare-workers-ai` | `CLOUDFLARE_API_KEY`; `openai-completions` | Custom / relay |
| `deepseek` | `DEEPSEEK_API_KEY`; `openai-completions` | DeepSeek API preset; relay as above |
| `fireworks` | `FIREWORKS_API_KEY`; `anthropic-messages`, `openai-completions` | Custom / relay |
| `github-copilot` | `COPILOT_GITHUB_TOKEN` or Copilot subscription OAuth; `anthropic-messages`, `openai-completions`, `openai-responses` | Custom / relay |
| `google` | `GEMINI_API_KEY`; `google-generative-ai` | Google Gemini API preset; relay as above |
| `google-vertex` | `GOOGLE_CLOUD_API_KEY` or Google Application Default Credentials; `google-vertex` | Custom / relay |
| `groq` | `GROQ_API_KEY`; `openai-completions` | Custom / relay |
| `huggingface` | `HF_TOKEN`; `openai-completions` | Custom / relay |
| `kimi-coding` | `KIMI_API_KEY` or Kimi Code subscription OAuth; `openai-completions` | Custom / relay |
| `meta` | `META_API_KEY` or Muse subscription OAuth; `openai-responses` | Custom / relay |
| `minimax` | `MINIMAX_API_KEY`; `anthropic-messages` | MiniMax preset uses OpenAI-compatible endpoint; relay as above |
| `minimax-cn` | `MINIMAX_CN_API_KEY`; `anthropic-messages` | Custom / relay |
| `mistral` | `MISTRAL_API_KEY`; `mistral-conversations` | Custom / relay |
| `moonshotai`, `moonshotai-cn` | `MOONSHOT_API_KEY`; `openai-completions` | Kimi (Moonshot AI) preset uses China endpoint; relay as above |
| `nvidia` | `NVIDIA_API_KEY`; `openai-completions` | Custom / relay |
| `openai` | `OPENAI_API_KEY` or ChatGPT subscription OAuth; `openai-responses` | OpenAI API preset; relay as above |
| `openai-codex` | ChatGPT subscription OAuth; `openai-codex-responses` | Webapp Continue with ChatGPT; scientific engine Codex bridge |
| `opencode`, `opencode-go` | `OPENCODE_API_KEY`; `anthropic-messages`, `google-generative-ai`, `openai-completions`, `openai-responses` | Custom / relay |
| `openrouter` | `OPENROUTER_API_KEY` or OAuth that creates an API key; `anthropic-messages`, `openai-completions` | OpenRouter API preset or webapp Sign in with OpenRouter; relay as above |
| `qwen-token-plan` | `QWEN_TOKEN_PLAN_TEAM_API_KEY` or `QWEN_TOKEN_PLAN_API_KEY`; `openai-completions` | Custom / relay |
| `qwen-token-plan-cn` | `QWEN_TOKEN_PLAN_TEAM_CN_API_KEY` or `QWEN_TOKEN_PLAN_CN_API_KEY`; `openai-completions` | Custom / relay |
| `qwen-token-plan-individual` | `QWEN_TOKEN_PLAN_INDIVIDUAL_API_KEY` or `QWEN_TOKEN_PLAN_API_KEY`; `openai-completions` | Custom / relay |
| `qwen-token-plan-individual-cn` | `QWEN_TOKEN_PLAN_INDIVIDUAL_CN_API_KEY` or `QWEN_TOKEN_PLAN_CN_API_KEY`; `openai-completions` | Custom / relay |
| `radius` | `RADIUS_API_KEY` or OAuth; `pi-messages` | Custom / relay |
| `together` | `TOGETHER_API_KEY`; `openai-completions` | Custom / relay |
| `typesafe` | `TYPESAFE_API_KEY`; classifier `typesafe-system-one` | Custom / relay for compatible chat endpoints |
| `vercel-ai-gateway` | `AI_GATEWAY_API_KEY`; `anthropic-messages` | Custom / relay |
| `xai` | `XAI_API_KEY` or SuperGrok / X Premium OAuth; `openai-responses` | Custom / relay |
| `xiaomi` | `XIAOMI_API_KEY`; `openai-completions` | Custom / relay |
| `xiaomi-token-plan-ams` | `XIAOMI_TOKEN_PLAN_AMS_API_KEY`; `openai-completions` | Custom / relay |
| `xiaomi-token-plan-cn` | `XIAOMI_TOKEN_PLAN_CN_API_KEY`; `openai-completions` | Custom / relay |
| `xiaomi-token-plan-sgp` | `XIAOMI_TOKEN_PLAN_SGP_API_KEY`; `openai-completions` | Custom / relay |
| `zai` | `ZAI_API_KEY`; `openai-completions` | Custom / relay |
| `zai-coding-cn` | `ZAI_CODING_CN_API_KEY`; `openai-completions` | Custom / relay |

For non-chat catalog entries, pi also uses `cloudflare-workers-ai-system-one` (cloudflare-workers-ai), `openai-decisions` (openai), `openrouter-images` (openrouter), and `typesafe-system-one` (github-copilot, opencode, openrouter, typesafe and vercel-ai-gateway).

Pi's AWS credential sources include profiles, access key pairs, bearer tokens, container and web-identity credentials; Vertex ADC also needs a project and location. Cloudflare needs account and, for its gateway, gateway identifiers. See the installed pi README and provider source for those additional settings. The webapp also offers Qwen (`dashscope`), Zhipu (`zhipu`), Doubao (`volcengine-ark`), SiliconFlow (`siliconflow`), Ollama (`ollama`), LM Studio (`lmstudio`), and CLIProxyAPI (`easyicu-local`) presets, each with its configured compatible endpoint ([preset definitions](../src/easyicu/webserver/static/js/screens-guided-pi-provider.js#L56)).

## Subscription and account terms

For pi's subscription OAuth flows, see the provider's terms: [Anthropic](https://www.anthropic.com/legal/consumer-terms), [OpenAI / ChatGPT and Codex](https://openai.com/policies/terms-of-use/) ([Sign in with ChatGPT terms](https://openai.com/policies/sign-in-with-chatgpt-terms/)), [GitHub Copilot](https://docs.github.com/en/site-policy/github-terms/github-terms-for-additional-products-and-features), [Kimi](https://www.kimi.com/user/agreement/en/modelUse), [Meta](https://dev.meta.ai/legal/terms-of-service), and [xAI](https://x.ai/legal). OpenRouter's account OAuth creates an API key; see [OpenRouter terms](https://openrouter.ai/terms). Radius also offers account OAuth; see the [gateway](https://radius.pi.dev/) provider’s terms.
