# Historia — OWASP-hardened History Chatbot

History-only · Vision (image) support · Multi-model fallback chain · OWASP-hardened

## Model chain

**Main (vision-capable):**
1. `qwen/qwen2.5-vl-72b-instruct:free` — OpenRouter free
2. `google/gemini-2.0-flash-exp:free` — OpenRouter free
3. `meta-llama/llama-3.2-11b-vision-instruct:free` — OpenRouter free
4. `deepseek-chat` — DeepSeek paid (final fallback)

**Firewall:**
1. `deepseek/deepseek-chat:free` — OpenRouter free
2. `meta-llama/llama-3.1-8b-instruct:free` — OpenRouter free
3. `mistralai/mistral-7b-instruct:free` — OpenRouter free
4. `deepseek-chat` — DeepSeek paid (final fallback)

## Local dev

```bash
pip install -r requirements.txt
# edit .streamlit/secrets.toml with your keys
streamlit run app.py
```

## Deploy on Streamlit Community Cloud (free)

1. Push repo to GitHub (secrets.toml is gitignored)
2. Go to https://share.streamlit.io → New app
3. Select repo + app.py
4. Advanced settings → Secrets → paste:

```toml
OPENROUTER_API_KEY = "sk-or-v1-your-key-here"
DEEPSEEK_API_KEY   = "sk-your-deepseek-key-here"
```

5. Deploy.

## OWASP coverage

| Threat | Mitigation |
|--------|-----------|
| LLM01 Prompt Injection | Regex client-side + LLM firewall classifies every input |
| LLM02 Insecure Output | Raw API errors never exposed to UI |
| LLM04 Model DoS | 2s cooldown + rolling 5-msg history + 1200 char limit |
| LLM05 Insecure Output Handling | html.escape() on all model output |
| LLM06 Sensitive Info | Keys only in st.secrets — never in code |
| LLM07 Prompt Leakage | System prompt instructs model to never reveal instructions |
