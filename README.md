# Unified Sports Intelligence

Streamlit prototype for a single-workflow, multi-provider sports analysis system. Users enter an event and choose **Analyze Game**. Every configured provider is called concurrently for an independent prediction, then participating providers automatically receive the combined findings for peer review when a material disagreement remains. A statistical aggregation layer produces one recommendation and exposes participation, failures, revisions, rationale, and risk in the optional AI War Room.

## Run locally

Python 3.10+:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

## Deploy a live app

GitHub Pages serves static files only; it cannot run this Python app or safely hold provider API keys. To get a live interactive URL, deploy this repository with [Streamlit Community Cloud](https://share.streamlit.io/): choose **Create app**, select `jasenweaver/sports-ai-consensus`, branch `main`, and `app.py`. Add provider credentials in the app's **Settings → Secrets** before analysis. The app reads credentials and model IDs from Streamlit Secrets or server environment variables. Add only the providers you intend to enable.

## Operator configuration

Configure provider keys and model IDs as Streamlit Secrets or server environment variables. An entry is operational only when its API key and model are set. Providers are never selected by the user.

| Provider | Environment variables |
|---|---|
| OpenAI | `OPENAI_API_KEY`, `OPENAI_MODEL` |
| Anthropic Claude | `ANTHROPIC_API_KEY`, `ANTHROPIC_MODEL` |
| Google Gemini | `GEMINI_API_KEY`, `GEMINI_MODEL` |
| xAI Grok | `XAI_API_KEY`, `XAI_MODEL` |
| DeepSeek | `DEEPSEEK_API_KEY`, `DEEPSEEK_MODEL` |
| Perplexity | `PERPLEXITY_API_KEY`, `PERPLEXITY_MODEL` |
| Meta Llama | `LLAMA_API_KEY`, `LLAMA_MODEL`, `LLAMA_API_URL` |

Endpoints use the providers' OpenAI-compatible chat completions API, except Anthropic's Messages API. Meta model hosting varies; set `LLAMA_API_URL` to the operator's compatible endpoint. API compatibility and model availability depend on the selected account/model. Never commit API keys. Provider requests incur API cost; the built-in review limit defaults to three rounds.

Optional limits:

* `MAX_REVIEW_ROUNDS` (1–4, default 3)
* `REVIEW_DISAGREEMENT_THRESHOLD` (range 0–1, default 0.16 spread-probability range)
* `AI_REQUEST_TIMEOUT_SECONDS` (default 90)
* `SPORTS_AI_HISTORY_PATH` (default `analysis_history.json`)

## Workflow and limitations

1. Perplexity gathers current event information and source URLs when configured. The user can also supply evidence and source links. Other configured providers receive the same package.
2. All configured providers independently analyze the evidence concurrently.
3. If independent cover-probability estimates materially disagree, all successful providers review the shared analyses. Further rounds continue within the configured cap.
4. A weighted statistical aggregation produces probabilities and median score/line estimates. Weights remain neutral until at least eight verified Brier-score records exist for a provider; all operational providers continue to participate. The app does not claim that agreement guarantees correctness.
5. The recommendation distinguishes a predicted winner from a market selection. Users can enter American odds for A's selected primary market and the Over; the prototype applies the same listed price to the opposing side, so check both prices before relying on the EV estimate. It recommends a selection only when estimated expected value is at least 2% per unit; otherwise it passes. This is an unvalidated screening heuristic, not a verified betting edge.

This prototype does not guarantee source completeness, live odds accuracy, push/draw handling, calibrated sport-specific probabilities, or profitable picks. Scores may not be meaningful for some sports. Result recording is manual; only verified results should be entered. Local JSON history is not multi-user or production-grade storage. Before deployment, use managed secret storage, persistent database storage, user authentication, rate/cost controls, source provenance checks, API integration tests, and appropriate legal review for the intended markets.
