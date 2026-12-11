"""Answer generation with structured citations.

WORKING CODE: `build_prompt` — the exact prompt contract shared with the
generator model, unit-tested for marker labels and abstention instruction.
`OpenAICompatGenerator` is genuinely working HTTP glue for any
OpenAI-compatible endpoint (vLLM, Ollama, LM Studio), so the API works against
a local model server with no cloud key.

IMPLEMENT (Week 3):
- Add response-format enforcement (JSON schema with answer + markers) if the
  served model supports guided decoding; keep plain-text parsing as fallback.
- Week 4: streaming + progressive citation validation endpoint.
"""

from __future__ import annotations

from typing import Protocol

from ..config import Settings
from ..models import Retrieved

SYSTEM_PROMPT = """You are a financial research assistant answering ONLY from the
numbered evidence passages below. Rules:
1. Cite every factual sentence with the markers of the passages it uses, e.g. [c2][c5].
2. Copy numbers exactly as written in evidence. Never compute or estimate a
   number unless the calculation itself appears in the evidence.
3. If the evidence cannot answer the question, reply exactly: INSUFFICIENT_EVIDENCE.
4. Prefer recent filings; if passages conflict on a figure, say so and cite both.
"""


def build_prompt(question: str, evidence: list[Retrieved]) -> tuple[str, str]:
    """Return (system, user). Evidence chunks are labeled c1..cN in order;
    labels are the contract with secrag.grounding.citation validation."""
    blocks = []
    for i, r in enumerate(evidence, start=1):
        meta = " | ".join(x for x in (r.chunk.form, r.chunk.item, r.chunk.filing_date) if x)
        blocks.append(f"[c{i}] ({meta}) {r.chunk.text}")
    user = "Evidence:\n\n" + "\n\n".join(blocks) + f"\n\nQuestion: {question}\nAnswer:"
    return SYSTEM_PROMPT, user


class Generator(Protocol):
    def generate(self, question: str, evidence: list[Retrieved]) -> str: ...


class OpenAICompatGenerator:
    """WORKING CODE: chat-completions client via httpx; base URL/model from
    Settings. Works with Ollama (http://localhost:11434/v1) and vLLM."""

    def __init__(self, settings: Settings) -> None:
        self.base_url = settings.llm_base_url.rstrip("/")
        self.model = settings.llm_model
        self.api_key = settings.llm_api_key
        self.max_tokens = settings.llm_max_tokens
        self.temperature = settings.llm_temperature

    def generate(self, question: str, evidence: list[Retrieved]) -> str:
        import httpx

        system, user = build_prompt(question, evidence)
        resp = httpx.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={
                "model": self.model,
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
            timeout=120,
        )
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"].strip()


class EchoGenerator:
    """WORKING CODE: test/fixture generator that concatenates evidence labels —
    exercises the grounding gate without any model server."""

    def generate(self, question: str, evidence: list[Retrieved]) -> str:
        if not evidence:
            return "INSUFFICIENT_EVIDENCE"
        return " ".join(f"Quoted passage [c{i}]." for i in range(1, len(evidence) + 1))
