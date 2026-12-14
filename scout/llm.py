"""All LLM access goes through this file, so provider, retries and fallback live in one place."""
import time

from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage

from .config import FALLBACK_LLM_MODEL, LLM_MODEL


class LLMError(Exception):
    """The LLM failed on every attempt (and the fallback model, if any)."""


def get_llm(model_name: str | None = None):
    return init_chat_model(model_name or LLM_MODEL, temperature=0, max_retries=2, timeout=90)


def structured_call(schema, messages: list, attempts: int = 3):
    """Ask the model for output matching a Pydantic `schema`.

    On malformed output or API errors: retry (feeding the error back to the model),
    then try the fallback model. Raises LLMError only if everything fails.
    """
    models = [LLM_MODEL] + ([FALLBACK_LLM_MODEL] if FALLBACK_LLM_MODEL else [])
    last_error: Exception | None = None
    for model_name in models:
        runnable = get_llm(model_name).with_structured_output(schema)
        convo = list(messages)
        for attempt in range(attempts):
            try:
                result = runnable.invoke(convo)
                if result is None:
                    raise ValueError("model returned no structured output")
                return result
            except Exception as exc:  # validation errors, parse errors, API errors
                last_error = exc
                convo = list(messages) + [HumanMessage(
                    content=f"Your previous answer was invalid ({str(exc)[:300]}). "
                            "Answer again, strictly following the required schema."
                )]
                time.sleep(min(2 ** attempt, 4))
    raise LLMError(f"LLM failed after retries: {last_error}")


def get_tool_model(tools: list):
    """A model with tools attached; the model decides which tool calls to make."""
    return get_llm().bind_tools(tools)


def check_llm() -> None:
    """Quick test call so a wrong model name / API key fails immediately with a clear message."""
    try:
        get_llm().invoke("Reply with the single word: OK")
    except Exception as exc:
        raise LLMError(
            f"Could not reach the AI model '{LLM_MODEL}'.\n"
            f"Check LLM_MODEL and your API key in the .env file.\nDetails: {str(exc)[:400]}"
        ) from exc
