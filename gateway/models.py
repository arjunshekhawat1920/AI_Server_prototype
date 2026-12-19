from pydantic import BaseModel, Field, field_validator


class GenerateRequest(BaseModel):
    client_name: str = Field(min_length=1, max_length=100)
    prompt: str = Field(min_length=1, max_length=8000)
    max_tokens: int = Field(default=128, ge=1, le=2048)
    model: str | None = Field(default=None, max_length=200)
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    cache_response: bool = False

    @field_validator("client_name", "prompt")
    @classmethod
    def reject_blank_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("must contain non-whitespace text")
        return value


class ServerGenerateRequest(GenerateRequest):
    request_id: str = Field(min_length=1)


class GenerateResponse(BaseModel):
    request_id: str
    client_name: str
    server_id: str
    model: str
    requested_model: str | None
    mode: str
    backend: str
    response: str
    response_time_ms: float
    cache_status: str
    fallback_used: bool = False
