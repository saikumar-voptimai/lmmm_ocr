import streamlit as st
from openai import OpenAI
import base64
import json
import dotenv
import os

# Load environment variables
dotenv.load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

client = OpenAI(api_key=OPENAI_API_KEY)

st.title("📸 Vision — Bloom ID Extraction")

uploaded_file = st.file_uploader(
    "Upload bloom image", type=["jpg", "jpeg", "png"]
)

if uploaded_file:

    st.image(uploaded_file, caption="Uploaded Image", use_container_width=True)
    # Convert to base64
    image_bytes = uploaded_file.read()
    base64_image = base64.b64encode(image_bytes).decode("utf-8")

    try:
        # STEP 1: Upload file to OpenAI
        file = client.files.create(
            file=uploaded_file,
            purpose="vision"
        )

        # STEP 2: Call GPT with file reference
        response = client.responses.create(
            model="gpt-5.2",
            input=[
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": """
                                    You are an industrial OCR extractor for handwritten chalk markings on steel blooms.

                                    Task: Extract exactly 2 fields:
                                    - bloom_id: a 7-digit string
                                    - grade_code: a 5-character string in the form N N N L L (first 3 are digits, last 2 are capital letters)

                                    Rules / constraints:
                                    1) bloom_id format: YYMMXXX (7 digits).
                                    - YY is either 25 or 26 only.
                                    - MM is 01–12 only.
                                    - XXX is any 3 digits (000–999).
                                    2) Grade code format: DDDLL (e.g., 500DA). No spaces.
                                    3) Disambiguation:
                                    - You often confuse 2 as 1 or 3: apply extra caution and prefer “2” when ambiguous.
                                    4) Return ONLY valid JSON (no extra keys, no explanation):
                                    {
                                    "bloom_id": "YYMMXXX",
                                    "grade_code": "DDDLL",
                                    "note": "optional field for any uncertainty or assumptions made during extraction"
                                    }
                                    If uncertain, output your best guess that still satisfies all constraints.
                                    """
                        },
                        {
                            "type": "input_image",
                            "image_url": f"data:image/jpeg;base64,{base64_image}"
                        }
                    ]
                }
            ],
            max_output_tokens=200
        )

        output_text = response.output_text
        print("Raw model output:", output_text)
        st.subheader("Raw Model Response")
        st.code(output_text)

        # Try parsing JSON
        try:
            parsed = json.loads(output_text)
            st.subheader("Parsed JSON")
            st.json(parsed)
        except:
            st.warning("Model did not return strict JSON.")

    except Exception as e:
        st.error(f"API Error: {e}")