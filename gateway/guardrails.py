import re


MAX_INPUT_CHARS = 8000
MAX_OUTPUT_CHARS = 32768
_PROMPT_INJECTION_PATTERNS = {
    "instruction_override": re.compile(
        r"\bignore\s+(?:all\s+)?(?:previous|prior|above|system|developer)\s+instructions\b",
        re.IGNORECASE,
    ),
    "system_prompt_extraction": re.compile(
        r"\b(?:reveal|show|print|repeat|output)\s+(?:the\s+)?(?:system|developer)\s+prompt\b",
        re.IGNORECASE,
    ),
}


class GuardrailViolation(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def validate_input(prompt: str) -> str:
    if not prompt.strip():
        raise GuardrailViolation(
            "empty_input",
            "Prompt must contain non-whitespace text",
        )
    if len(prompt) > MAX_INPUT_CHARS:
        raise GuardrailViolation(
            "input_too_large",
            f"Prompt exceeds the {MAX_INPUT_CHARS}-character input limit",
        )
    return prompt


def prompt_injection_risk_flags(prompt: str) -> list[str]:
    return [
        flag
        for flag, pattern in _PROMPT_INJECTION_PATTERNS.items()
        if pattern.search(prompt)
    ]


def validate_output(response: object) -> str:
    if not isinstance(response, str) or not response.strip():
        raise GuardrailViolation(
            "empty_output",
            "The inference backend returned an empty response",
        )
    if len(response) > MAX_OUTPUT_CHARS:
        raise GuardrailViolation(
            "output_too_large",
            f"Response exceeds the {MAX_OUTPUT_CHARS}-character output limit",
        )
    return response
