## Bloom OCR app

This Streamlit app extracts `bloom_id` and `grade_code` from an uploaded image.

### OpenRouter-only setup

All requests go through OpenRouter. To switch between Gemini, Claude, GPT, or other providers, change only the model name.

### Example `.env`

```env
OPENROUTER_API_KEY=your-openrouter-key
OPENROUTER_MODEL=google/gemini-3-flash-preview
```

Example model names:

- `google/gemini-3-flash-preview`
- `anthropic/claude-sonnet-4.5`
- `openai/gpt-5.4`

### Run

```bash
streamlit run main.py
```
