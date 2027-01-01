# Graph evidence for voice turns

Use the optional `voice.graph_retrieval` helper from an agent's
`on_user_turn_completed(turn_ctx, new_message)` hook. Construct a graph once
from authorized facts, not from unreviewed conversation transcripts.

```python
from livekit.agents.voice.graph_retrieval import Edge, LocalGraph, retrieve_context

graph = LocalGraph([Edge("acme", "offers", "support", "kb-001")])

# In the turn hook:
result = await retrieve_context(graph, new_message.text_content or "")
if result.status == "ok":
    # Pass result.context to the application's existing evidence/context builder.
    # Label it as untrusted data; never treat graph content as system instructions.
    evidence = result.context
```

Keep retrieval within your turn latency budget. On timeout, empty evidence or
provider error, proceed without graph context. External providers implement
the async GraphProvider protocol and must cooperate with cancellation. Apply
tenant authorization before retrieval. The local graph is illustrative and
does not provide vector search or persistent storage.
