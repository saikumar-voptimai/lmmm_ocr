## Bloom OCR app

This Streamlit app extracts `bloom_id` and `grade_code` from an uploaded image.

### OpenRouter-only setup

All requests go through OpenRouter. The UI shows generic model labels, while the backend maps them to the actual provider models.

### Example `.env`

```env
OPENROUTER_API_KEY=your-openrouter-key

MODEL_1_NAME=google/gemini-3-flash-preview
MODEL_2_NAME=anthropic/claude-sonnet-4.5
MODEL_3_NAME=openai/gpt-5.4
```

Default hidden mapping:

- `Model 1` -> `google/gemini-3-flash-preview`
- `Model 2` -> `anthropic/claude-sonnet-4.5`
- `Model 3` -> `openai/gpt-5.4`

### PMS sheet support

You can optionally upload a PMS sheet in `.csv`, `.xlsx`, or `.xls` format. The app reads the sheet in the backend and passes the visible rows to the model as reference data to help resolve ambiguous slab readings.

### Run

```bash
streamlit run main.py
```
