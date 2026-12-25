# TypeSafe plugin for LiveKit Agents

Install with `uv add "livekit-agents[typesafe]"`. Set `TYPESAFE_API_KEY` in the environment.

```python
from livekit.agents import http, llm
from livekit.plugins import typesafe

async with http.open():
    model = typesafe.DecisionModel()
    response = await model.evaluate(
        input="Can I talk to someone?",
        decisions={"handoff": llm.Probability("The caller wants to speak to a human.")},
    )
    print(response.results.get("handoff"))
```
