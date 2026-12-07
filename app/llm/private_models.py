"""Aplica la política al payload de cada SDK, incluidas llamadas estructuradas y SSE."""

from langchain_anthropic import ChatAnthropic
from langchain_core.runnables.config import ensure_config
from langchain_openai import ChatOpenAI

from app.safety.provider_privacy import ProviderPrivacyError, redact_provider_payload


class _PrivatePayload:
    def _get_request_payload(self, input_, *, stop=None, **kwargs):
        payload = super()._get_request_payload(input_, stop=stop, **kwargs)
        return redact_provider_payload(payload, context=ensure_config().get("configurable"))


class PrivateChatOpenAI(_PrivatePayload, ChatOpenAI):
    pass


class PrivateChatAnthropic(_PrivatePayload, ChatAnthropic):
    def get_num_tokens_from_messages(self, *args, **kwargs):
        # Anthropic implementa este método con otra API remota de conteo.
        raise ProviderPrivacyError("remote_token_count_blocked")
