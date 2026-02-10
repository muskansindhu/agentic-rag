from __future__ import annotations


class LLMError(RuntimeError):
    pass


class BaseLLM:
    def generate(self, system: str, prompt: str, temperature: float = 0.2, max_tokens: int = 600) -> str:
        raise NotImplementedError


class OpenAILLM(BaseLLM):
    def __init__(self, api_key: str, model: str):
        if not api_key:
            raise LLMError("OPENAI_API_KEY is not set")
        from openai import OpenAI

        self.client = OpenAI(api_key=api_key)
        self.model = model

    def generate(self, system: str, prompt: str, temperature: float = 0.2, max_tokens: int = 600) -> str:
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            return response.choices[0].message.content or ""
        except Exception as exc:
            raise LLMError(str(exc)) from exc


def build_llm(api_key: str, model: str) -> BaseLLM:
    return OpenAILLM(api_key=api_key, model=model)
