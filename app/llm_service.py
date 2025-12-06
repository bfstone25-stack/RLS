
from __future__ import annotations
from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential
from app.config import Config

class LLMService:
    """OpenAI-compatible client for vLLM/OpenAI endpoints."""
    def __init__(self) -> None:
        self.client = OpenAI(base_url=Config.LLM_BASE_URL, api_key=Config.LLM_API_KEY)
        self.model = Config.LLM_MODEL

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=2, max=10))
    def cot(self, question: str, evidence: str, feedback: str | None = None) -> str:
        sys_prompt = (
            "You are a clinical reasoning assistant. Use [TEMPORAL] and [CAUSAL] tags. "
            "Ground claims to evidence snippets when possible."
        )
        messages = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"Question:\n{question}\nEvidence:\n{evidence}"},
        ]
        if feedback:
            messages.append({"role": "user", "content": f"Correction:\n{feedback}"})
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.0,
            max_tokens=1024,
        )
        return resp.choices[0].message.content
