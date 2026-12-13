"""Release a validated sentence only from public knowledge generation."""

from langchain_core.messages import AIMessageChunk, ToolMessage

from app.api.message_text import extract_message_text
from app.safety.vita_delivery import classify_output, emergency_delivery_reason
from app.voice.answers import direct_answer
from app.voice.delivery import VoiceSentenceEmitter, format_voice_answer


class VoicePrefix:
    """Hold planning, clinical records, retries and incomplete sentences until final validation."""

    def __init__(self, language):
        self.language = language
        self.sent = ""
        self.parts = []
        self.closed = False
        self.raw = ""
        self.emitter = VoiceSentenceEmitter(language)

    def feed(self, chunk, state, utterance):
        if self.closed or not state:
            return ""
        message, metadata = chunk
        if metadata.get("langgraph_node") != "answer" or not isinstance(message, AIMessageChunk):
            return ""
        turn = state["messages"][state.get("turn_start_index", 0) :]
        calls = [
            call for m in turn if m.additional_kwargs.get("vita_prepared") for call in m.tool_calls
        ]
        if (
            len(calls) != 1
            or calls[0]["name"] != "retrieve_knowledge"
            or calls[0]["args"].get("scope", "program") != "program"
            or not isinstance(turn[-1], ToolMessage)
            or turn[-1].status != "success"
            or turn[-1].tool_call_id != calls[0]["id"]
            or message.tool_call_chunks
            or message.tool_calls
        ):
            self.closed = True
            return ""
        fragment = extract_message_text(message.content)
        if not fragment:
            return ""
        self.parts.append(fragment)
        self.raw += fragment
        if len(self.raw) > 512:
            self.closed = True
            return ""
        prefix = self.emitter.feed(fragment)
        if not prefix:
            return ""
        self.closed = True
        # Do not let formatting conceal a blocked instruction or expose a
        # tentative value. Hold numbers, markup and rewrites for the full pass.
        if (
            not self.raw.startswith(prefix)
            or any(c.isdigit() for c in prefix)
            or emergency_delivery_reason(prefix, utterance, "")
            or classify_output(prefix, turn=turn)
            or classify_output(self.raw, turn=turn)
            or direct_answer(prefix, self.language, utterance=utterance, greeted=True) != prefix
            or format_voice_answer(prefix, language=self.language, has_results=True) != prefix
        ):
            return ""
        self.sent = prefix
        return prefix

    def tokens(self):
        # Preserve provider token boundaries, stopping at the approved sentence.
        remaining = len(self.sent)
        for part in self.parts:
            if remaining <= 0:
                break
            yield part[:remaining]
            remaining -= len(part)

    def finish(self, text):
        if not self.sent:
            return text
        if text.startswith(self.sent):
            return text[len(self.sent) :]
        return " " + text
