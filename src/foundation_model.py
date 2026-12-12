
import json
import os
import re
from typing import Any

from dotenv import load_dotenv
from openai import (
    OpenAI,
    APIError,
    APIConnectionError,
    APITimeoutError,
    AuthenticationError,
    RateLimitError,
)


# ==================================================
# 1. CONFIGURATION
# ==================================================

load_dotenv()

REQUIRED_FIELDS = {
    "age",
    "gender",
    "bmi",
    "glucose",
    "blood_pressure",
    "cholesterol",
    "diagnosis",
}

NUMERIC_BOUNDS = {
    "age": (18, 85),
    "bmi": (16, 45),
    "glucose": (65, 220),
    "blood_pressure": (80, 190),
    "cholesterol": (100, 320),
}

VALID_CATEGORIES = {
    "gender": ["Male", "Female"],
    "diagnosis": ["Diabetes", "Healthy"],
}

DEFAULT_MODEL = "gemini-3.5-flash-lite"

MAX_RECORDS_PER_REQUEST = 500
MAX_RETRIES = 2


# ==================================================
# 2. FOUNDATION MODEL CLIENT
# ==================================================

class FoundationModelClient:
    """
    Google Gemini client using the OpenAI-compatible API.

    Generates synthetic healthcare records from
    DP-protected aggregate statistics.
    """

    def __init__(self):

        api_key = os.getenv("LLM_API_KEY")

        base_url = os.getenv(
            "LLM_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/"
        )

        self.model = os.getenv(
            "LLM_MODEL",
            DEFAULT_MODEL
        )

        if not api_key:
            raise ValueError(
                "LLM_API_KEY is missing. "
                "Please configure your .env file."
            )

        self.client = OpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=120.0,
            max_retries=2,
        )

        print(f"Foundation Model initialized: {self.model}")


    # ==================================================
    # 3. BUILD GENERATION PROMPT
    # ==================================================

    def _build_prompt(
        self,
        protected_statistics: dict,
        n_records: int
    ) -> str:
        """
        Build a prompt using only protected statistics.
        """

        statistics_json = json.dumps(
            protected_statistics,
            indent=2,
            ensure_ascii=False
        )

        prompt = f"""
You are a synthetic healthcare data generation system.

Your task is to generate exactly {n_records}
artificial healthcare records.

IMPORTANT PRIVACY RULES:
- Use ONLY the aggregate statistics provided below.
- Do not request or infer access to original patient records.
- Do not reproduce real patient identities.
- Generate entirely artificial records.
- Do not claim that these records represent real patients.

DP-PROTECTED AGGREGATE STATISTICS:

{statistics_json}

REQUIRED DATA SCHEMA:

Each record must contain exactly these seven fields:

1. age: integer between 18 and 85.
2. gender: "Male" or "Female".
3. bmi: number between 16 and 45.
4. glucose: number between 65 and 220.
5. blood_pressure: number between 80 and 190.
6. cholesterol: number between 100 and 320.
7. diagnosis: "Diabetes" or "Healthy".

GENERATION REQUIREMENTS:

- Generate exactly {n_records} records.
- Use realistic numerical values within the specified bounds.
- Respect the aggregate statistics as approximate targets.
- Use the provided gender proportions as approximate targets.
- Use the provided diagnosis proportions as approximate targets.
- Preserve plausible variation between records.
- Do not generate identical records repeatedly.
- Age must always be an integer.
- All numerical values must be JSON numbers.
- Do not add any extra fields.

OUTPUT FORMAT:

Return one valid JSON object with this exact structure:

{{
    "records": [
        {{
            "age": 42,
            "gender": "Female",
            "bmi": 26.5,
            "glucose": 98.0,
            "blood_pressure": 118.0,
            "cholesterol": 185.0,
            "diagnosis": "Healthy"
        }}
    ]
}}

STRICT JSON RULES:

- Return JSON only.
- Use double quotes for all keys and strings.
- Do not use Markdown code fences.
- Do not include explanations.
- Do not include comments.
- Do not include trailing commas.
- The records array must contain exactly {n_records} objects.
"""

        return prompt


    # ==================================================
    # 4. EXTRACT JSON FROM RESPONSE
    # ==================================================

    @staticmethod
    def _parse_json(content: str) -> dict:
        """
        Parse JSON and tolerate optional Markdown fences.
        """

        if not content or not content.strip():
            raise ValueError("Gemini returned an empty response.")

        cleaned = content.strip()

        # Remove Markdown code fences if present
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE
        )

        cleaned = re.sub(
            r"\s*```$",
            "",
            cleaned
        )

        cleaned = cleaned.strip()

        try:
            result = json.loads(cleaned)

        except json.JSONDecodeError as error:
            start = max(0, error.pos - 200)
            end = min(len(cleaned), error.pos + 200)

            diagnostic = cleaned[start:end]

            raise ValueError(
                "Gemini returned invalid JSON. "
                f"Parser error: {error}. "
                f"Content around error: {diagnostic}"
            ) from error

        if not isinstance(result, dict):
            raise ValueError(
                "The JSON response must be an object."
            )

        return result


    # ==================================================
    # 5. VALIDATE ONE RECORD
    # ==================================================

    @staticmethod
    def _validate_record(record: dict) -> dict:
        """
        Validate the structure and values of one record.
        """

        if not isinstance(record, dict):
            raise ValueError("Each record must be a JSON object.")

        if set(record.keys()) != REQUIRED_FIELDS:
            missing = REQUIRED_FIELDS - set(record.keys())
            extra = set(record.keys()) - REQUIRED_FIELDS

            raise ValueError(
                f"Invalid record fields. "
                f"Missing: {missing}, Extra: {extra}"
            )

        validated = {}

        # Numerical fields
        for field, (lower, upper) in NUMERIC_BOUNDS.items():

            value = record[field]

            if isinstance(value, bool) or not isinstance(
                value, (int, float)
            ):
                raise ValueError(
                    f"{field} must be numeric."
                )

            if not lower <= value <= upper:
                raise ValueError(
                    f"{field} must be between {lower} and {upper}."
                )

            if field == "age":

                if not isinstance(value, int):
                    raise ValueError(
                        "Age must be an integer."
                    )

                validated[field] = value

            else:
                validated[field] = float(value)

        # Categorical fields
        for field, allowed_values in VALID_CATEGORIES.items():

            value = record[field]

            if value not in allowed_values:
                raise ValueError(
                    f"Invalid value for {field}: {value}. "
                    f"Allowed values: {allowed_values}"
                )

            validated[field] = value

        return validated


    # ==================================================
    # 6. VALIDATE COMPLETE RESPONSE
    # ==================================================

    def _validate_response(
        self,
        result: dict,
        expected_records: int
    ) -> list:
        """
        Validate all generated records.
        """

        if "records" not in result:
            raise ValueError(
                "JSON response does not contain 'records'."
            )

        records = result["records"]

        if not isinstance(records, list):
            raise ValueError(
                "'records' must be a JSON array."
            )

        if len(records) != expected_records:
            raise ValueError(
                f"Expected {expected_records} records, "
                f"received {len(records)}."
            )

        validated_records = []

        for index, record in enumerate(records):

            try:
                validated = self._validate_record(record)

                validated_records.append(validated)

            except ValueError as error:
                raise ValueError(
                    f"Invalid record at index {index}: {error}"
                ) from error

        return validated_records


    # ==================================================
    # 7. GENERATE SYNTHETIC RECORDS
    # ==================================================

    def generate_synthetic_records(
        self,
        protected_statistics: dict,
        n_records: int = 100
    ) -> list:
        """
        Generate synthetic healthcare records using Gemini.

        Only DP-protected aggregate statistics are provided
        to the foundation model.
        """

        if not isinstance(n_records, int) or isinstance(
            n_records, bool
        ):
            raise ValueError("n_records must be an integer.")

        if not 1 <= n_records <= MAX_RECORDS_PER_REQUEST:
            raise ValueError(
                f"n_records must be between 1 and "
                f"{MAX_RECORDS_PER_REQUEST}."
            )

        if not isinstance(protected_statistics, dict):
            raise ValueError(
                "protected_statistics must be a dictionary."
            )

        if not protected_statistics:
            raise ValueError(
                "Protected statistics cannot be empty."
            )

        prompt = self._build_prompt(
            protected_statistics=protected_statistics,
            n_records=n_records
        )

        for attempt in range(1, MAX_RETRIES + 2):

            print(
                f"Gemini generation attempt "
                f"{attempt}/{MAX_RETRIES + 1}..."
            )

            try:

                response = self.client.chat.completions.create(
                    model=self.model,

                    messages=[
                        {
                            "role": "system",
                            "content": (
                                "You generate artificial healthcare "
                                "data and return strictly valid JSON."
                            )
                        },
                        {
                            "role": "user",
                            "content": prompt
                        }
                    ],

                    response_format={
                        "type": "json_object"
                    },

                    temperature=0.2,

                    max_tokens=6000
                )

                choice = response.choices[0]

                content = choice.message.content

                # Detect incomplete responses
                if choice.finish_reason == "length":
                    raise ValueError(
                        "Gemini response was truncated because "
                        "the output token limit was reached."
                    )

                if choice.finish_reason == "content_filter":
                    raise ValueError(
                        "Gemini blocked the response due to "
                        "its content filter."
                    )

                # Parse JSON
                result = self._parse_json(content)

                # Validate all records
                records = self._validate_response(
                    result=result,
                    expected_records=n_records
                )

                print(
                    f"Successfully generated "
                    f"{len(records)} synthetic records."
                )

                return records

            except (
                ValueError,
                json.JSONDecodeError
            ) as error:

                print(f"Generation validation error: {error}")

                if attempt > MAX_RETRIES:
                    raise RuntimeError(
                        "Gemini could not generate valid "
                        "synthetic records after multiple attempts."
                    ) from error

                print("Retrying generation...")

            except AuthenticationError as error:

                raise RuntimeError(
                    "Gemini authentication failed. "
                    "Check your API key."
                ) from error

            except RateLimitError as error:

                raise RuntimeError(
                    "Gemini API rate limit reached. "
                    "Please wait before retrying."
                ) from error

            except APITimeoutError as error:

                if attempt > MAX_RETRIES:
                    raise RuntimeError(
                        "Gemini request timed out repeatedly."
                    ) from error

                print("Gemini request timed out. Retrying...")

            except APIConnectionError as error:

                if attempt > MAX_RETRIES:
                    raise RuntimeError(
                        "Could not connect to Gemini API."
                    ) from error

                print("Connection error. Retrying...")

            except APIError as error:

                raise RuntimeError(
                    f"Gemini API error: {error}"
                ) from error

            except Exception as error:

                raise RuntimeError(
                    f"Unexpected generation error: {error}"
                ) from error

        raise RuntimeError(
            "Synthetic data generation failed."
        )
