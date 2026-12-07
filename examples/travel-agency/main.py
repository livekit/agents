import os
from urllib.parse import urlparse

from dotenv import load_dotenv

# before the agents import: they build their models from these keys
load_dotenv()

import flights_backend_agent  # noqa: E402
import frontend_agent  # noqa: E402
import hotels_backend_agent  # noqa: E402
import payments_backend_agent  # noqa: E402

from livekit.agents import AgentServer, cli  # noqa: E402
from livekit.agents.storage import AgentDBStorage, SQLiteStorage  # noqa: E402

# one worker for all four: the front desk, and each desk on its own partition of the thread;
# threads live in agent-db on LiveKit Cloud and in local SQLite on any other server
host = urlparse(os.environ.get("LIVEKIT_URL", "")).hostname or ""
cloud = host.endswith((".livekit.cloud", ".livekit.run"))
server = AgentServer(storage=AgentDBStorage() if cloud else SQLiteStorage(), agent_name="getaway")
server.add(
    frontend_agent.front_desk,
    flights_backend_agent.desk,
    hotels_backend_agent.desk,
    payments_backend_agent.desk,
)

if __name__ == "__main__":
    cli.run_app(server)
