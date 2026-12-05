# Warm transfer example (supervisor escalation)

This example shows a warm transfer workflow for call centers when a customer requests escalation.

**Flow**:

1. Customer requests escalation
2. Agent places the customer on hold
3. Agent contacts the next escalation point (supervisor)
4. Agent briefs the supervisor with a summary
5. Agent connects the supervisor to the customer

**How it works with LiveKit**

- The agent creates a new Room to reach the supervisor and places a SIP call with `CreateSIPParticipant`.
- A separate `AgentSession` is used to share context with the supervisor.
- When the supervisor agrees, `MoveParticipant` API moves the supervisor into the customer's Room.

**Using the WarmTransferTask**

The `WarmTransferTask` from `livekit.agents.beta.workflows` simplifies the warm transfer flow. You don't need to implement the transfer logic yourself - just call the task with the target phone number and SIP trunk ID:

```python
result = await WarmTransferTask(
    sip_call_to=SUPERVISOR_PHONE_NUMBER,
    sip_trunk_id=SIP_TRUNK_ID,
    chat_ctx=self.chat_ctx,  # Provides conversation history to the supervisor
)
```


# Usage

**Prerequisites**

- A [LiveKit Cloud](https://livekit.io) account
- SIP trunks configured (inbound & outbound) [guide](https://docs.livekit.io/sip/quickstarts/configuring-sip-trunk/)
- Two phone numbers, one to call the agent, the other for escalation
- A SIP dispatch rule to trigger `sip-inbound` agent when dialed

**Environment variables**
- LIVEKIT_SIP_OUTBOUND_TRUNK: the outbound SIP trunk ID
- LIVEKIT_SUPERVISOR_PHONE_NUMBER: the phone number of the supervisor (including + and country-code)

**Run the agent**

```python
python warm_transfer.py dev
```

## Twilio connector transfers with the original caller ID

[`twilio_connector_warm_transfer.py`](twilio_connector_warm_transfer.py) dials the
supervisor through the [Twilio Connector](https://docs.livekit.io/telephony/connectors/twilio/)
and Twilio's Calls API. This requires LiveKit Cloud and Twilio credentials.

As shipped, this example uses the business number. It does not receive or store
inbound Twilio webhooks. To demonstrate caller-ID forwarding, implement
`inbound_caller_id()` using your server-side store for the current inbound `CallSid`;
the placeholder currently returns an empty number/token pair.

To show the inbound customer's number to the supervisor instead of your Twilio number,
pass `original_caller_number` (the inbound call's `From`) together with
`twilio_call_token` (its `CallToken`), both captured from the validated voice webhook:

```python
result = await TwilioConnectorWarmTransferTask(
    SUPERVISOR_PHONE_NUMBER,
    twilio_from_number=TWILIO_FROM_NUMBER,
    original_caller_number=inbound_from,
    twilio_call_token=inbound_call_token,
    chat_ctx=self.chat_ctx,
)
```

If Twilio rejects the preserved caller ID with HTTP 400 and
error [21210](https://www.twilio.com/docs/api/errors/21210) (From not verified) or
[21212](https://www.twilio.com/docs/api/errors/21212) (invalid From), the task retries
once from `twilio_from_number` without the token; other errors are not retried. Keep the
token in server-side state, out of prompts, chat history, logs, and participant attributes.

Keep the number/token pair together, keyed by the inbound `CallSid`;
the token does not authorize an arbitrary caller ID. Without a token (including an
empty token), the task uses the business number even if `original_caller_number`
is supplied. Transport timeouts and unrelated errors never trigger a second dial.

Cancellation and ringing timeouts return promptly while cleanup continues in the
background. If in-flight creation returns a call SID, the task attempts to cancel
that call while the worker is alive. Provider failure or worker shutdown can still
prevent cleanup.

## Twilio Elastic SIP Trunking transfers with the original caller ID

This applies only when your outbound trunk terminates on Twilio Elastic SIP Trunking.
Other SIP providers do not use this header; keep `warm_transfer.py` as it is for them.

With Twilio's [immutable call forwarding](https://www.twilio.com/en-us/changelog/elastic-sip-trunking---immutable-call-forwarding-with-calltoken-)
(public beta), Elastic SIP Trunking adds an `X-Twilio-CallToken` header to each inbound
trunk call. Sending that header back unchanged on the outbound call, with the customer's
number as the caller, lets Twilio show the customer's number to the supervisor. The
existing `sip_number` and `sip_headers` options of `WarmTransferTask` are enough:

```python
import json

from livekit import rtc
from livekit.agents import get_job_context


async def twilio_caller_id(caller: rtc.RemoteParticipant | None) -> dict:
    """WarmTransferTask options that show the supervisor the customer's number."""
    fallback = {"sip_number": SIP_NUMBER}  # your business number
    if caller is None or caller.kind != rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
        return fallback
    caller_number = caller.attributes.get("sip.phoneNumber")
    if not caller_number:
        return fallback
    try:
        response = await get_job_context().room.local_participant.perform_rpc(
            destination_identity=caller.identity,
            method="lk.sip.GetRemoteHeaders",
            payload=json.dumps({"include": ["X-Twilio-CallToken"]}),
        )
        headers = json.loads(response).get("headers") or {}
        token = next((v for k, v in headers.items() if k.lower() == "x-twilio-calltoken"), None)
    except (rtc.RpcError, ValueError, AttributeError):
        return fallback
    if not isinstance(token, str) or not token:
        return fallback
    return {"sip_number": caller_number, "sip_headers": {"X-Twilio-CallToken": token}}
```

Then, in `_start_transfer` of `warm_transfer.py`, pass those options in place of
`sip_number`:

```python
return await WarmTransferTask(
    sip_call_to=SUPERVISOR_PHONE_NUMBER,
    sip_trunk_id=SIP_TRUNK_ID,
    **await twilio_caller_id(self.session.room_io.linked_participant),
    chat_ctx=self.chat_ctx,
    extra_instructions=SUMMARY_INSTRUCTIONS,
)
```

Setup:

1. Enroll your Twilio account in the CallToken beta. Without it, Twilio sends no token.
2. Set `LIVEKIT_SIP_OUTBOUND_TRUNK` to an outbound trunk that terminates on Twilio
   Elastic SIP Trunking, and `LIVEKIT_SIP_NUMBER` to your business number.

No inbound header mapping is needed: `lk.sip.GetRemoteHeaders` reads the header from
the caller's SIP leg. Do not map `X-Twilio-CallToken` into participant attributes.

Fallback and safety notes:

- If the caller is not a SIP participant, the header is missing, or the dispatch rule
  hides the caller's number (`hide_phone_number`), the supervisor sees
  `LIVEKIT_SIP_NUMBER` instead.
- The token is valid only with the customer's number from the same inbound call. It
  does not authorize an arbitrary caller ID.
- If Twilio rejects the forwarded call, the task fails and the customer conversation
  resumes; there is no automatic retry from the business number.
- Twilio tokens can exceed 1 KB. LiveKit accepts SIP header values up to 4 KB;
  self-hosted SIP servers built on older `livekit/protocol` releases reject values over
  1,024 bytes before dialing.
- Keep the token out of prompts, chat history, and logs. RPC responses are recorded in
  traces as PII (`lk.pii.rpc.response`), so keep PII redaction on if you export traces.
- LiveKit SIP can also populate `sip.twilio.callToken` on the participant.
  The SDK can copy that attribute to traces as `lk.sip.twilio.callToken`,
  which PII redaction leaves intact.

## Telnyx SIP trunk transfers with the original caller ID

This applies only when your outbound trunk terminates on Telnyx. Other SIP providers
have their own caller-ID rules; keep `warm_transfer.py` as it is for them.

For an inbound call from customer A to your Telnyx number B, followed by a transfer
to supervisor C, [Telnyx requires](https://support.telnyx.com/en/articles/13117410-how-external-call-transfers-work):

- The original A-to-B call must still be active when dialing C.
- The outbound call must present A as the caller and include a SIP `Diversion`
  header identifying B.

The existing `sip_number` and `sip_headers` options of `WarmTransferTask` are enough.
Both numbers come from the caller's own SIP attributes, so they belong to the same
inbound call. The `Diversion` value below is one valid form; Telnyx requires only
that it identify number B:

```python
import re

from livekit import rtc

E164 = re.compile(r"\+[1-9][0-9]{1,14}")


def telnyx_caller_id(caller: rtc.RemoteParticipant | None) -> dict:
    """WarmTransferTask options that show the supervisor the customer's number."""
    fallback = {"sip_number": SIP_NUMBER}  # your business number
    if caller is None or caller.kind != rtc.ParticipantKind.PARTICIPANT_KIND_SIP:
        return fallback
    customer_number = caller.attributes.get("sip.phoneNumber", "")
    telnyx_number = caller.attributes.get("sip.trunkPhoneNumber", "")
    if not (E164.fullmatch(customer_number) and E164.fullmatch(telnyx_number)):
        return fallback
    return {
        "sip_number": customer_number,
        "sip_headers": {"Diversion": f"<sip:{telnyx_number}@sip.telnyx.com>;reason=unconditional"},
    }
```

Then, in `_start_transfer` of `warm_transfer.py`, pass those options in place of
`sip_number`:

```python
return await WarmTransferTask(
    sip_call_to=SUPERVISOR_PHONE_NUMBER,
    sip_trunk_id=SIP_TRUNK_ID,
    **telnyx_caller_id(self.session.room_io.linked_participant),
    chat_ctx=self.chat_ctx,
    extra_instructions=SUMMARY_INSTRUCTIONS,
)
```

In the [Telnyx trunk setup](https://docs.livekit.io/sip/quickstarts/configuring-telnyx-trunk/),
set both the inbound origination and destination number formats to `+E.164`.
Set `LIVEKIT_SIP_OUTBOUND_TRUNK` to an outbound trunk that terminates on Telnyx, and
`LIVEKIT_SIP_NUMBER` to your business number. No CallToken or Telnyx-specific SDK
option is needed.

Fallback and troubleshooting notes:

- If the caller is not a SIP participant, or either number is missing or not in E.164
  form, the supervisor sees `LIVEKIT_SIP_NUMBER` instead.
- The customer's call stays connected while the supervisor is briefed, which
  satisfies the active-call requirement.
- If Telnyx rejects the call, the task fails and the customer conversation resumes;
  there is no automatic retry from the business number.
- For `403 Unverified origination number D51`, check that the A-to-B call is still
  active and that `Diversion` names the Telnyx number B that received the call.
  Inspect the outbound SIP INVITE to confirm the header reaches Telnyx.
