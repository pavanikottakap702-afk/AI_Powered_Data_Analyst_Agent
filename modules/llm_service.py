"""
LLM Service Module
Provides unified connectivity to multiple AI providers:
1. Groq (Free Llama 3.3 70B, Llama 3.1 8B, Mixtral) - Ultra-fast, 100% Free Tier, No Credit Card needed.
2. Google Gemini (Gemini 1.5 Flash, 2.0 Flash, 1.5 Pro) - Via SDK and direct REST fallback.
3. OpenRouter (Free community models: Llama 3.3, DeepSeek R1).
4. Offline Grounded Engine (Zero API key needed, deterministic multi-agent pipeline).

Includes auto-detection of provider based on key format:
- `gsk_...` -> Groq
- `sk-or-...` -> OpenRouter
- `AIzaSy...` or `AQ....` -> Google Gemini
"""

import os
import json
import logging
from typing import Dict, Any, Optional, Tuple, List
import requests
from dotenv import load_dotenv

# Load .env if present
load_dotenv()

logger = logging.getLogger(__name__)

# Providers and their default models
PROVIDER_GROQ = "Groq (Free Llama 3.3 / 3.1)"
PROVIDER_GEMINI = "Google Gemini"
PROVIDER_OPENROUTER = "OpenRouter (Free Models)"
PROVIDER_OFFLINE = "Offline Grounded Engine (No Key Needed)"

# =============================================================================
# PRE-DEFINED API KEY CONFIGURATION
# Set your API key here or in .env. The application will automatically
# load and use this pre-defined key on startup with zero manual input required.
# =============================================================================
PREDEFINED_GROQ_API_KEY = os.getenv("GROQ_API_KEY", "").strip()

SUPPORTED_PROVIDERS = [
    PROVIDER_GROQ,
    PROVIDER_GEMINI,
    PROVIDER_OPENROUTER,
    PROVIDER_OFFLINE,
]

PROVIDER_MODELS = {
    PROVIDER_GROQ: [
        "openai/gpt-oss-120b",
        "llama-3.1-8b-instant",
    ],
    PROVIDER_GEMINI: [
        "gemini-1.5-flash",
        "gemini-2.0-flash",
        "gemini-1.5-pro",
    ],
    PROVIDER_OPENROUTER: [
        "meta-llama/llama-3.3-70b-instruct:free",
        "google/gemini-2.0-flash-exp:free",
        "deepseek/deepseek-r1:free",
    ],
    PROVIDER_OFFLINE: [
        "deterministic-grounded-agent",
    ],
}

DEFAULT_PROVIDER = PROVIDER_GROQ
DEFAULT_MODEL = "openai/gpt-oss-120b"
SUPPORTED_MODELS = PROVIDER_MODELS[PROVIDER_GEMINI]  # backward compat list


def auto_detect_provider(api_key: Optional[str]) -> str:
    """Infers the AI provider based on the key prefix."""
    if not api_key:
        return DEFAULT_PROVIDER
    k = str(api_key).strip()
    if k.startswith("gsk_"):
        return PROVIDER_GROQ
    elif k.startswith("sk-or-"):
        return PROVIDER_OPENROUTER
    elif k.startswith("AIzaSy") or k.startswith("AQ."):
        return PROVIDER_GEMINI
    return DEFAULT_PROVIDER


def get_resolved_api_key(provided_key: Optional[str] = None, provider: str = DEFAULT_PROVIDER) -> Optional[str]:
    """
    Resolves the API key from various configuration sources with priority:
    1. provided_key parameter (e.g. from UI input)
    2. PREDEFINED_GROQ_API_KEY (configured in program or .env)
    3. Environment variables (GROQ_API_KEY, GEMINI_API_KEY, OPENROUTER_API_KEY)
    4. Streamlit secrets
    """
    if provided_key and str(provided_key).strip():
        return str(provided_key).strip()

    if PREDEFINED_GROQ_API_KEY:
        return PREDEFINED_GROQ_API_KEY

    # Environment variables depending on provider
    if provider == PROVIDER_GROQ:
        env_key = os.getenv("GROQ_API_KEY")
    elif provider == PROVIDER_OPENROUTER:
        env_key = os.getenv("OPENROUTER_API_KEY")
    else:
        env_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")

    if env_key and str(env_key).strip():
        return str(env_key).strip()

    # Fallback to any general key found in env
    for k in ["GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"]:
        v = os.getenv(k)
        if v and str(v).strip():
            return str(v).strip()

    # Streamlit secrets check
    try:
        import streamlit as st
        if hasattr(st, "secrets"):
            for sk in ["GROQ_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY", "OPENROUTER_API_KEY"]:
                if sk in st.secrets:
                    return str(st.secrets[sk]).strip()
    except Exception:
        pass

    return None


def _resilient_http_post(url: str, headers: Dict[str, str], payload: Dict[str, Any], timeout: int = 15, retries: int = 2) -> requests.Response:
    """Makes an HTTP POST request with automatic retries and clean error handling for DNS/network glitches."""
    import time
    last_exc = None
    for attempt in range(retries + 1):
        try:
            return requests.post(url, headers=headers, json=payload, timeout=timeout)
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(0.6)

    # Format human-friendly error if DNS or network failed
    err_str = str(last_exc)
    if "11001" in err_str or "NameResolutionError" in err_str or "getaddrinfo failed" in err_str:
        domain = url.split("//")[-1].split("/")[0]
        raise ConnectionError(
            f"🌐 Internet / DNS Resolution Error (Errno 11001): Could not reach '{domain}'. "
            "Please check that your computer is connected to the internet/Wi-Fi and click '🔌 Test API' again. "
            "(If you are working offline, select 'Offline Grounded Engine' from the provider list to run with 0 external network calls)."
        )
    raise last_exc


def get_groq_available_models(key: str) -> List[str]:
    """Fetches the exact list of available active chat models for the given Groq API key."""
    preferred_order = [
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "llama-3.3-70b-versatile",
        "llama3-70b-8192",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
    ]
    try:
        url = "https://api.groq.com/openai/v1/models"
        headers = {"Authorization": f"Bearer {key}"}
        resp = requests.get(url, headers=headers, timeout=6)
        if resp.status_code == 200:
            data = resp.json()
            raw_ids = [m["id"] for m in data.get("data", []) if "id" in m]
            chat_models = [
                m for m in raw_ids
                if not any(x in m.lower() for x in ["whisper", "prompt-guard", "guard", "embed", "safeguard"])
            ]
            if chat_models:
                sorted_models = [m for m in preferred_order if m in chat_models]
                sorted_models += [m for m in chat_models if m not in sorted_models]
                return sorted_models
    except Exception:
        pass
    return [
        "llama-3.1-8b-instant",
        "openai/gpt-oss-120b",
        "openai/gpt-oss-20b",
        "qwen/qwen3.8-27b",
        "llama-3.3-70b-versatile",
        "llama3-8b-8192",
        "mixtral-8x7b-32768",
    ]


def test_llm_connection(
    api_key: Optional[str] = None,
    provider: str = PROVIDER_GROQ,
    model: Optional[str] = None
) -> Tuple[bool, str]:
    """
    Tests connectivity to the chosen AI provider with a lightweight prompt.
    Returns (success: bool, message: str).
    """
    if provider == PROVIDER_OFFLINE:
        return True, "Offline Grounded Engine is active. (Zero external API dependencies, 100% free)."

    # Auto-detect provider if key looks distinct
    if api_key:
        detected = auto_detect_provider(api_key)
        if detected != provider and api_key.startswith(("gsk_", "sk-or-", "AIzaSy", "AQ.")):
            provider = detected

    key = get_resolved_api_key(api_key, provider=provider)
    if not key:
        return False, f"No API key provided for {provider}. Please paste your key in the sidebar."

    chosen_model = model or PROVIDER_MODELS.get(provider, [""])[0]

    # 1. GROQ (Free Llama 3.3 / Llama 3.1)
    if provider == PROVIDER_GROQ:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": chosen_model if chosen_model in PROVIDER_MODELS[PROVIDER_GROQ] else "llama-3.1-8b-instant",
            "messages": [{"role": "user", "content": "Reply with 'OK' if you can read this."}],
            "max_tokens": 10,
            "temperature": 0.1
        }
        try:
            resp = _resilient_http_post(url, headers=headers, payload=payload, timeout=12)
            if resp.status_code == 200:
                return True, f"Successfully connected to Groq ({chosen_model}). 100% Free AI is active!"
            elif resp.status_code == 401:
                return False, "Groq Error (401): Invalid API Key. Please verify your Groq key from console.groq.com/keys."
            elif resp.status_code == 404:
                # 404 means the requested model is not available on this specific account/tier
                # Automatically query available models and retry with an active one
                available = get_groq_available_models(key)
                fallback_model = "llama-3.1-8b-instant"
                for cand in available:
                    if cand != chosen_model:
                        fallback_model = cand
                        break
                payload["model"] = fallback_model
                retry_resp = _resilient_http_post(url, headers=headers, payload=payload, timeout=12)
                if retry_resp.status_code == 200:
                    return True, f"Successfully connected to Groq! (Switched from '{chosen_model}' to active model '{fallback_model}')"
                else:
                    return False, f"Groq Error (404): Model '{chosen_model}' is not available on your account. Please select '{fallback_model}' in the Model dropdown."
            else:
                err_text = resp.json().get("error", {}).get("message", resp.text)
                return False, f"Groq Error ({resp.status_code}): {err_text}"
        except Exception as e:
            return False, f"{str(e)}"

    # 2. OPENROUTER (Free Models)
    elif provider == PROVIDER_OPENROUTER:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": chosen_model if chosen_model in PROVIDER_MODELS[PROVIDER_OPENROUTER] else "meta-llama/llama-3.3-70b-instruct:free",
            "messages": [{"role": "user", "content": "Reply with 'OK' if you can read this."}],
            "max_tokens": 10,
            "temperature": 0.1
        }
        try:
            resp = _resilient_http_post(url, headers=headers, payload=payload, timeout=12)
            if resp.status_code == 200:
                return True, f"Successfully connected to OpenRouter ({chosen_model})!"
            else:
                err_text = resp.json().get("error", {}).get("message", resp.text)
                return False, f"OpenRouter Error ({resp.status_code}): {err_text}"
        except Exception as e:
            return False, f"{str(e)}"

    # 3. GOOGLE GEMINI
    else:
        test_prompt = "Reply with 'OK' if you can read this."
        gemini_model = chosen_model if chosen_model in PROVIDER_MODELS[PROVIDER_GEMINI] else "gemini-1.5-flash"

        # Try SDK first
        try:
            import google.generativeai as genai
            genai.configure(api_key=key)
            gmodel = genai.GenerativeModel(gemini_model)
            response = gmodel.generate_content(test_prompt)
            if response and response.text:
                return True, f"Successfully connected to Gemini API using model '{gemini_model}'."
        except Exception as sdk_err:
            logger.warning(f"SDK failed, trying REST: {sdk_err}")

        # REST API fallback
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{gemini_model}:generateContent?key={key}"
        headers = {"Content-Type": "application/json"}
        payload = {
            "contents": [{"parts": [{"text": test_prompt}]}],
            "generationConfig": {"temperature": 0.1, "maxOutputTokens": 20}
        }
        try:
            resp = _resilient_http_post(url, headers=headers, payload=payload, timeout=12)
            if resp.status_code == 200:
                return True, f"Successfully connected to Gemini REST API using model '{gemini_model}'."
            else:
                err_data = resp.json().get("error", {})
                err_msg = err_data.get("message", resp.text)
                if resp.status_code == 403 and "free tier is not available" in err_msg.lower():
                    friendly_msg = (
                        "⚠️ **Google Cloud Project Restriction (403):**\n"
                        "The Gemini API free tier is disabled for the Google Cloud project where this key was created.\n\n"
                        "💡 **Recommendation:** Switch AI Provider in the sidebar to **Groq (Free Llama 3.3)** — it is 100% free with no credit card required!"
                    )
                    return False, friendly_msg
                return False, f"Gemini API returned error ({resp.status_code}): {err_msg}"
        except Exception as e:
            return False, f"{str(e)}"


def call_llm(
    prompt: str,
    system_instruction: Optional[str] = None,
    provider: Optional[str] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    temperature: float = 0.2,
    response_json: bool = False,
    timeout: int = 25
) -> Tuple[Optional[str], Optional[str]]:
    """
    Universal LLM caller supporting Groq, Gemini, and OpenRouter.
    Returns (generated_text, error_message).
    """
    # Detect provider from key if not explicitly set
    chosen_provider = provider or auto_detect_provider(api_key)
    if api_key:
        detected = auto_detect_provider(api_key)
        if detected != chosen_provider and api_key.startswith(("gsk_", "sk-or-", "AIzaSy", "AQ.")):
            chosen_provider = detected

    if chosen_provider == PROVIDER_OFFLINE:
        return None, "Offline mode selected"

    key = get_resolved_api_key(api_key, provider=chosen_provider)
    if not key:
        return None, f"No API key configured for {chosen_provider}."

    # 1. GROQ API CALL
    if chosen_provider == PROVIDER_GROQ:
        url = "https://api.groq.com/openai/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }
        chosen_model = model if (model and model in PROVIDER_MODELS[PROVIDER_GROQ]) else "llama-3.1-8b-instant"
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_json:
            payload["response_format"] = {"type": "json_object"}

        try:
            resp = _resilient_http_post(url, headers=headers, payload=payload, timeout=timeout)
            if resp.status_code == 404:
                # Automatic fallback to active model
                available = get_groq_available_models(key)
                for cand in available:
                    if cand != chosen_model:
                        payload["model"] = cand
                        retry_resp = _resilient_http_post(url, headers=headers, payload=payload, timeout=timeout)
                        if retry_resp.status_code == 200:
                            resp = retry_resp
                            break

            if resp.status_code == 200:
                data = resp.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                return content.strip(), None
            else:
                err_text = resp.json().get("error", {}).get("message", resp.text)
                return None, f"Groq Error ({resp.status_code}): {err_text}"
        except Exception as e:
            return None, f"Groq request error: {str(e)}"

    # 2. OPENROUTER API CALL
    elif chosen_provider == PROVIDER_OPENROUTER:
        url = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json"
        }
        chosen_model = model if (model and model in PROVIDER_MODELS[PROVIDER_OPENROUTER]) else "meta-llama/llama-3.3-70b-instruct:free"
        messages = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        messages.append({"role": "user", "content": prompt})

        payload = {
            "model": chosen_model,
            "messages": messages,
            "temperature": temperature,
        }
        if response_json:
            payload["response_format"] = {"type": "json_object"}

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                return content.strip(), None
            else:
                err_text = resp.json().get("error", {}).get("message", resp.text)
                return None, f"OpenRouter Error ({resp.status_code}): {err_text}"
        except Exception as e:
            return None, f"OpenRouter request error: {str(e)}"

    # 3. GOOGLE GEMINI API CALL
    else:
        chosen_model = model if (model and model in PROVIDER_MODELS[PROVIDER_GEMINI]) else "gemini-1.5-flash"

        # Try SDK
        try:
            import google.generativeai as genai
            genai.configure(api_key=key)
            generation_config = {"temperature": temperature}
            if response_json:
                generation_config["response_mime_type"] = "application/json"

            gmodel = genai.GenerativeModel(
                model_name=chosen_model,
                system_instruction=system_instruction if system_instruction else None,
                generation_config=generation_config
            )
            resp = gmodel.generate_content(prompt)
            if resp and resp.text:
                return resp.text.strip(), None
        except Exception as sdk_err:
            logger.info(f"Gemini SDK fallback: {sdk_err}")

        # REST API fallback
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{chosen_model}:generateContent?key={key}"
        headers = {"Content-Type": "application/json"}
        prompt_full = f"[System Instruction]: {system_instruction}\n\n[User]: {prompt}" if system_instruction else prompt
        payload = {
            "contents": [{"parts": [{"text": prompt_full}]}],
            "generationConfig": {"temperature": temperature}
        }
        if response_json:
            payload["generationConfig"]["responseMimeType"] = "application/json"

        try:
            resp = requests.post(url, headers=headers, json=payload, timeout=timeout)
            if resp.status_code == 200:
                data = resp.json()
                candidates = data.get("candidates", [])
                if candidates:
                    parts = candidates[0].get("content", {}).get("parts", [])
                    if parts:
                        return parts[0].get("text", "").strip(), None
                return None, "Gemini returned empty response."
            else:
                err_data = resp.json().get("error", {})
                return None, f"Gemini Error ({resp.status_code}): {err_data.get('message', resp.text)}"
        except Exception as e:
            return None, f"Gemini request failed: {str(e)}"


# Backwards-compatible aliases
def call_gemini(
    prompt: str,
    system_instruction: Optional[str] = None,
    api_key: Optional[str] = None,
    model: str = DEFAULT_MODEL,
    temperature: float = 0.2,
    response_json: bool = False,
    timeout: int = 25
) -> Tuple[Optional[str], Optional[str]]:
    """Backwards-compatible wrapper routing to call_llm."""
    return call_llm(
        prompt=prompt,
        system_instruction=system_instruction,
        api_key=api_key,
        model=model,
        temperature=temperature,
        response_json=response_json,
        timeout=timeout
    )


def test_gemini_connection(api_key: Optional[str] = None, model: str = DEFAULT_MODEL) -> Tuple[bool, str]:
    """Backwards-compatible wrapper routing to test_llm_connection."""
    return test_llm_connection(api_key=api_key, model=model)


def parse_llm_json(raw_text: str) -> Optional[Dict[str, Any]]:
    """
    Robust JSON parser for LLM outputs.
    Extracts JSON even if wrapped in markdown ```json ... ``` blocks.
    """
    if not raw_text:
        return None

    cleaned = raw_text.strip()
    if cleaned.startswith("```json"):
        cleaned = cleaned[7:]
    elif cleaned.startswith("```"):
        cleaned = cleaned[3:]
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3]
    cleaned = cleaned.strip()

    try:
        return json.loads(cleaned)
    except Exception:
        import re
        match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
        if match:
            try:
                return json.loads(match.group(1))
            except Exception:
                pass
    return None
