import base64
import json
import os

import dotenv
import pandas as pd
import streamlit as st
from openai import OpenAI


PROMPT = """
You are an industrial OCR extractor for handwritten chalk markings on steel blooms.

Task: Extract exactly 2 fields:
- bloom_id: a 7-digit string
- grade_code: It can be either: 1. a 5-character string in the form N N N L L (first 3 are digits, last 2 are capital letters)
or, 2. a 4 digit number (e.g., 2830)
3. CLASS and single number N (e.g., CLASS 4)

Rules / constraints:
1) bloom_id format: YYMMXXX (7 digits).
- YY is either 25 or 26 only.
- MM is 01-12 only.
- XXX is any 3 digits (000-999).
2) Grade code format: DDDLL (e.g., 500DA). 
3) Return ONLY valid JSON (no extra keys, no explanation):
{
  "bloom_id": "YYMMXXX",
  "grade_code": "DDDLL",
  "note": "optional field for any uncertainty or assumptions made during extraction"
}
If uncertain, output your best guess that still satisfies all constraints.
""".strip()

OPENROUTER_API_KEY_ENV = "OPENROUTER_API_KEY"
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"


dotenv.load_dotenv()


MODEL_ALIASES = {
    "Model 1": os.getenv("MODEL_1_NAME", "google/gemini-3-flash-preview"),
    "Model 2": os.getenv("MODEL_2_NAME", "anthropic/claude-sonnet-4.5"),
    "Model 3": os.getenv("MODEL_3_NAME", "openai/gpt-5.4"),
}
MAX_PMS_ROWS = 150
MAX_PMS_COLUMNS = 12


def build_openai_compatible_client(api_key: str, base_url: str | None) -> OpenAI:
    client_kwargs = {"api_key": api_key}
    if base_url:
        client_kwargs["base_url"] = base_url
    return OpenAI(**client_kwargs)


def build_prompt(pms_reference: str | None) -> str:
    if not pms_reference:
        return PROMPT

    return (
        f"{PROMPT}\n\n"
        "Reference PMS sheet data is provided below. Use it only to resolve ambiguity. "
        "If the image is unclear, prefer the closest valid slab entry from the PMS data when it is consistent with the visible marking.\n\n"
        f"PMS reference rows:\n{pms_reference}"
    )


def extract_openai_text(response) -> str:
    message = response.choices[0].message
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text_parts.append(item.get("text", ""))
        return "\n".join(part for part in text_parts if part).strip()
    return str(content)


def run_openai_compatible_ocr(
    api_key: str,
    model: str,
    prompt_text: str,
    base64_image: str,
    mime_type: str,
    base_url: str | None,
) -> str:
    client = build_openai_compatible_client(api_key=api_key, base_url=base_url)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt_text},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:{mime_type};base64,{base64_image}"
                        },
                    },
                ],
            }
        ],
        max_tokens=300,
    )
    return extract_openai_text(response)


def parse_json_response(raw_text: str) -> dict:
    cleaned = raw_text.strip()
    decoder = json.JSONDecoder()

    candidates = [cleaned]
    if cleaned.startswith("```"):
        fence_stripped = cleaned.strip("`")
        candidates.append(fence_stripped.removeprefix("json").strip())

    brace_index = cleaned.find("{")
    if brace_index != -1:
        candidates.append(cleaned[brace_index:])

    for candidate in candidates:
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass

        for index, char in enumerate(candidate):
            if char != "{":
                continue
            try:
                parsed, _ = decoder.raw_decode(candidate[index:])
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                continue

    raise json.JSONDecodeError("No valid JSON object found", raw_text, 0)


def normalize_result(parsed: dict) -> dict:
    bloom_id = str(parsed.get("bloom_id", "")).strip()
    grade_code = str(parsed.get("grade_code", "")).strip()
    return {
        "bloom_id": bloom_id,
        "grade_code": grade_code,
    }


def load_pms_reference(uploaded_pms_file) -> str | None:
    if uploaded_pms_file is None:
        return None

    extension = os.path.splitext(uploaded_pms_file.name)[1].lower()
    if extension == ".csv":
        dataframe = pd.read_csv(uploaded_pms_file, dtype=str).fillna("")
    elif extension in {".xlsx", ".xls"}:
        dataframe = pd.read_excel(uploaded_pms_file, dtype=str).fillna("")
    else:
        raise ValueError("Unsupported PMS file type.")

    visible_columns = [column for column in dataframe.columns if not str(column).startswith("Unnamed")]
    trimmed = dataframe[visible_columns].head(MAX_PMS_ROWS)

    if len(trimmed.columns) > MAX_PMS_COLUMNS:
        trimmed = trimmed.iloc[:, :MAX_PMS_COLUMNS]

    row_texts = []
    for _, row in trimmed.iterrows():
        parts = []
        for column, value in row.items():
            cleaned_value = str(value).strip()
            if cleaned_value:
                parts.append(f"{column}: {cleaned_value}")
        if parts:
            row_texts.append(" | ".join(parts))

    return "\n".join(row_texts) or None


st.title("Bloom ID Extraction")
st.caption("Upload an image to extract the bloom ID and grade code.")

api_key = os.getenv(OPENROUTER_API_KEY_ENV, "")

with st.sidebar:
    st.header("Settings")
    selected_model_label = st.selectbox("Model", list(MODEL_ALIASES.keys()))
    uploaded_pms_file = st.file_uploader(
        "PMS sheet (optional)",
        type=["csv", "xlsx", "xls"],
        help="Upload the production management schedule sheet to help resolve ambiguous readings.",
    )

uploaded_file = st.file_uploader("Upload bloom image", type=["jpg", "jpeg", "png"])

if uploaded_file and not api_key:
    st.error("Model access is not configured. Add the API key in the local environment before running OCR.")

if uploaded_file and api_key:
    st.image(uploaded_file, caption="Uploaded image", use_container_width=True)
    mime_type = uploaded_file.type or "image/jpeg"
    base64_image = base64.b64encode(uploaded_file.getvalue()).decode("utf-8")

    try:
        pms_reference = load_pms_reference(uploaded_pms_file)
        prompt_text = build_prompt(pms_reference)
        output_text = run_openai_compatible_ocr(
            api_key=api_key,
            model=MODEL_ALIASES[selected_model_label],
            prompt_text=prompt_text,
            base64_image=base64_image,
            mime_type=mime_type,
            base_url=OPENROUTER_BASE_URL,
        )

        try:
            parsed = normalize_result(parse_json_response(output_text))
            st.subheader("Extraction result")
            st.json(parsed)
        except json.JSONDecodeError:
            st.warning("The response could not be parsed. Please try again with a clearer image.")

    except Exception:
        st.error("The extraction request could not be completed. Please try again.")