from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests
from requests import RequestException
from dotenv import load_dotenv

# Load .env from the project root (two levels up from this file or cwd)
_env_path = Path(__file__).parent.parent / ".env"
if not _env_path.exists():
    _env_path = Path(".") / ".env"
load_dotenv(dotenv_path=_env_path, override=False)


class OllamaError(RuntimeError):
    pass


@dataclass
class OllamaConfig:
    base_url: str
    chat_model: str
    embed_model: str
    api_key: str = ""
    use_openai_compat: bool = False
    timeout_seconds: int = 60

    @staticmethod
    def from_env() -> "OllamaConfig":
        return OllamaConfig(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/"),
            chat_model=os.getenv("OLLAMA_CHAT_MODEL", "llama3.1:8b"),
            embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            api_key=os.getenv("OLLAMA_API_KEY", ""),
            use_openai_compat=os.getenv("OLLAMA_USE_OPENAI_COMPAT", "false").lower() in {"1", "true", "yes"},
            timeout_seconds=int(os.getenv("OLLAMA_TIMEOUT_SECONDS", "120")),
        )


class OllamaClient:
    def __init__(self, config: Optional[OllamaConfig] = None) -> None:
        self.config = config or OllamaConfig.from_env()

    def _headers(self) -> Dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def generate(self, prompt: str, system: Optional[str] = None, temperature: float = 0.1) -> str:
        if self.config.use_openai_compat:
            url = f"{self.config.base_url}/v1/chat/completions"
            messages = []
            if system:
                messages.append({"role": "system", "content": system})
            messages.append({"role": "user", "content": prompt})
            payload = {
                "model": self.config.chat_model,
                "messages": messages,
                "temperature": temperature,
            }
        else:
            url = f"{self.config.base_url}/api/generate"
            payload = {
                "model": self.config.chat_model,
                "prompt": prompt,
                "stream": False,
                "options": {"temperature": temperature},
            }
            if system:
                payload["system"] = system

        try:
            response = requests.post(
                url,
                json=payload,
                headers=self._headers(),
                timeout=self.config.timeout_seconds,
            )
        except RequestException as exc:
            raise OllamaError(
                "Could not connect to Ollama endpoint. Verify OLLAMA_BASE_URL and OLLAMA_API_KEY (if needed)."
            ) from exc
        if response.status_code != 200:
            raise OllamaError(f"Ollama generate failed: {response.status_code} {response.text}")

        if self.config.use_openai_compat:
            data = response.json()
            choices = data.get("choices") or []
            if not choices:
                raise OllamaError("Chat response missing choices.")
            message = choices[0].get("message") or {}
            return str(message.get("content", "")).strip()

        # Handle both streaming (newline-delimited JSON) and single-object responses.
        return self._parse_ollama_generate(response.text)

    @staticmethod
    def _parse_ollama_generate(body: str) -> str:
        """Handles both streaming (newline-delimited JSON) and single-JSON Ollama responses."""
        accumulated = []
        for line in body.strip().splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                accumulated.append(obj.get("response", ""))
                if obj.get("done"):
                    break
            except json.JSONDecodeError:
                # Not JSON — treat entire body as raw text
                return body.strip()
        result = "".join(accumulated).strip()
        return result if result else body.strip()

    def generate_json(self, prompt: str, system: Optional[str] = None) -> Dict[str, Any]:
        raw = self.generate(prompt=prompt, system=system, temperature=0.0)
        try:
            return json.loads(raw)
        except json.JSONDecodeError:
            # Fallback for models that wrap JSON in markdown.
            start = raw.find("{")
            end = raw.rfind("}")
            if start >= 0 and end > start:
                return json.loads(raw[start : end + 1])
            raise OllamaError(f"Model returned non-JSON content: {raw}")

    def embed(self, text: str) -> List[float]:
        if self.config.use_openai_compat:
            url = f"{self.config.base_url}/v1/embeddings"
            payload: Dict[str, Any] = {"model": self.config.embed_model, "input": text}
        else:
            url = f"{self.config.base_url}/api/embeddings"
            payload = {"model": self.config.embed_model, "prompt": text}
        try:
            response = requests.post(
                url,
                json=payload,
                headers=self._headers(),
                timeout=self.config.timeout_seconds,
            )
        except RequestException as exc:
            raise OllamaError(
                "Could not connect to Ollama endpoint. Verify OLLAMA_BASE_URL and OLLAMA_API_KEY (if needed)."
            ) from exc
        if response.status_code != 200:
            raise OllamaError(f"Ollama embeddings failed: {response.status_code} {response.text}")

        data = response.json()
        if self.config.use_openai_compat:
            rows = data.get("data") or []
            embedding = rows[0].get("embedding") if rows else None
        else:
            embedding = data.get("embedding")
        if not embedding:
            raise OllamaError("Ollama embeddings response is missing 'embedding'.")
        return embedding
