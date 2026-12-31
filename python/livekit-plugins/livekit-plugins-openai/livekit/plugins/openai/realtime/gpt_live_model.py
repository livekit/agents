"""OpenAI and Azure entry points for the shared GPT-Live protocol."""

from livekit.agents.llm.gpt_live import (
    DecisionEventEnvelope as DecisionEventEnvelope,
    DecisionsOptions as DecisionsOptions,
    DecisionsTrigger as DecisionsTrigger,
    GPTLiveDelegation as GPTLiveDelegation,
    GPTLiveModel as _GPTLiveModel,
    GPTLiveVoices as GPTLiveVoices,
    GPTVoiceSession as GPTVoiceSession,
    ResponsesDelegationOptions as ResponsesDelegationOptions,
)

GPTLiveSession = GPTVoiceSession


class GPTLiveModel(_GPTLiveModel):
    """OpenAI GPT-Live full-duplex voice model, ready to pass to VoiceSession."""
