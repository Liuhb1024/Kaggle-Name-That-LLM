# opus085 extra-source audit

Rows are net-new only after the locked A1 rules, lineage inheritance, exact and
near-duplicate removal against the locked pool, and official-prompt exclusion.
Upstream authors selected prompts and rows with official-data statistics; treat any
gain as subject to that selection bias.

- net-new rows: 7047
- independent prompts: 493
- cells added to reference prompts: 430
- classes without net-new rows: 1

| class | net-new | quarantined potential |
|---|---:|---:|
| claude-fable-5 | 408 | 0 |
| claude-opus-4-6 | 344 | 0 |
| claude-opus-4-8 | 354 | 0 |
| claude-opus-5 | 385 | 0 |
| claude-sonnet-5 | 392 | 0 |
| gemini-3.1-pro-preview | 412 | 0 |
| gemini-3.6-flash | 391 | 0 |
| gemini-3.7-flash | 107 | 0 |
| gemini-3.8-flash | 387 | 0 |
| glm-5.3 | 413 | 995 |
| glm-5.3-flash | 423 | 978 |
| gpt-5.5 | 434 | 0 |
| gpt-5.6-luna | 440 | 0 |
| gpt-5.6-sol | 431 | 0 |
| gpt-5.6-terra | 423 | 0 |
| gpt-6-astra | 409 | 0 |
| kimi-k3 | 0 | 988 |
| qwen3.8-max | 894 | 998 |

## Contributing sources

- coltondowning/ntl-panel-completion: 430
- prvsiyan/prvsiyans-extended-name-that-llm-dataset: 6617
