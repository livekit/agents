const $ = (id) => document.getElementById(id);

// A random id per browser: its threads live under it.
const browser = (localStorage.browser ??= crypto.randomUUID());

let thread = null; // the open thread, or null for a new chat


// --- Rendering ---

async function get(path) {
  const res = await fetch(path);
  if (!res.ok) throw new Error(`${path.split("?")[0]}: ${res.status}`);
  return res.json();
}

function bubble(role, text) {
  const el = document.createElement("div");
  el.className = `bubble ${role}`;
  el.textContent = text;

  $("messages").querySelector(".hint")?.remove();
  $("messages").append(el);
  el.scrollIntoView({ block: "end" });
  return el;
}

function showError(err) {
  bubble("assistant pending", err.message);
}

async function listThreads() {
  const threads = await get(`threads?browser=${browser}`);

  const items = threads.map((t) => {
    const li = document.createElement("li");
    const created = new Date(t.created_at * 1000);
    li.textContent = created.toLocaleString([], { dateStyle: "medium", timeStyle: "short" });
    li.classList.toggle("open", t.id === thread);
    li.onclick = () => open(t.id).catch(showError);
    return li;
  });

  $("threads").replaceChildren(...items);
}

// The thread is the source of truth: always render it from what was stored.
async function open(id) {
  thread = id;
  const messages = await get(`threads/${id}`);

  $("messages").replaceChildren();
  for (const { role, text } of messages) bubble(role, text);
  await listThreads();
}


// --- Talking to the agent ---

// A2A JSON-RPC over HTTP to the agent's endpoint, answered with server-sent events.
async function call(token, agent, method, params) {
  const res = await fetch(`${agent}/chat/v1`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "A2A-Version": "1.0",
      Authorization: `Bearer ${token}`,
    },
    body: JSON.stringify({ jsonrpc: "2.0", id: 1, method, params }),
  });
  if (!res.ok) throw new Error((await res.json()).error ?? `chat: ${res.status}`);
  return res;
}

// An answer being written. Each event carries an `id:`, a cursor into the task's durable
// stream: after a dropped connection, SubscribeToTask resumes after the last one, so no part
// of the answer is lost or shown twice.
class Answer {
  constructor(bubble) {
    this.bubble = bubble;
    this.text = "";
    this.task = null; // { id, contextId } once the platform names the task
    this.cursor = null; // the id of the last event applied
    // Its events carry cursors: the agent keeps durable streams, so the answer can be resumed.
    this.resumable = false;
  }

  apply(result) {
    const event = result.task ?? result.artifactUpdate ?? result.statusUpdate;
    if (!this.task) this.task = { id: event.taskId ?? event.id, contextId: event.contextId };

    // Subscribing without a cursor begins with the task as it stands: the answer so far.
    if (result.task?.artifacts) {
      this.text = result.task.artifacts.flatMap((a) => a.parts).map((p) => p.text ?? "").join("");
    }
    for (const part of result.artifactUpdate?.artifact.parts ?? []) {
      this.text += part.text ?? "";
    }
    if (this.text) {
      this.bubble.textContent = this.text;
      this.bubble.classList.remove("pending");
    }

    // A question or a failure arrives as the final status message.
    const parts = (result.statusUpdate ?? result.task)?.status.message?.parts;
    if (parts && !this.text) this.bubble.textContent = parts.map((p) => p.text ?? "").join("");
  }

  // Applies every event of `res` until it ends. Throws when the connection drops or the stream
  // ends in an error (as when the agent detaches a reader that fell behind), both resumable, and
  // when the agent answers with a JSON-RPC error instead of an event stream (a refusal).
  async read(res) {
    if (!res.headers.get("Content-Type")?.startsWith("text/event-stream")) {
      const { error } = await res.json();
      throw Object.assign(new Error(error?.message ?? "no answer stream"), { rpc: true });
    }
    const reader = res.body.pipeThrough(new TextDecoderStream()).getReader();
    let buffer = "";
    let id = null;

    for (;;) {
      const { value, done } = await reader.read();
      if (done) return;

      const lines = (buffer += value).split("\n");
      buffer = lines.pop();

      for (const line of lines) {
        if (line.startsWith("id:")) id = line.slice(3).trim();
        if (!line.startsWith("data:")) continue;

        const { result, error } = JSON.parse(line.slice(5));
        if (error) throw new Error(error.message);
        this.apply(result);
        if (id) {
          if (!this.resumable) {
            this.resumable = true;
            // Kept across a reload: the page resumes the answer when it opens again.
            localStorage.pending = JSON.stringify(this.task);
          }
          this.cursor = id;
        }
        id = null;
      }
    }
  }

  // Follows the task from `this.cursor` (from the task as it stands without one) to its end.
  async resume() {
    const { token, agent } = await get(`token?browser=${browser}&thread=${this.task.contextId}`);
    const res = await call(token, agent, "SubscribeToTask", {
      id: this.task.id,
      contextId: this.task.contextId,
      ...(this.cursor && { offset: this.cursor }),
    });
    await this.read(res);
  }

  // Reads `res`, resuming after a dropped connection until the task's stream ends.
  async follow(res) {
    for (let attempt = 0; ; attempt++) {
      try {
        await (attempt === 0 && res ? this.read(res) : this.resume());
        break;
      } catch (err) {
        // Refused: resuming again would be refused too.
        if (err.rpc) delete localStorage.pending;
        if (err.rpc || !this.resumable || attempt >= 5) throw err;
        this.bubble.classList.add("pending");
        await new Promise((r) => setTimeout(r, 1000 * (attempt + 1)));
      }
    }
    delete localStorage.pending;
    await open(this.task?.contextId ?? thread);
  }
}

// Sends one message over A2A and streams the answer into its bubble.
// Without a contextId, the platform starts a new thread.
async function send(text) {
  bubble("user", text);
  const answer = new Answer(bubble("assistant pending", "…"));

  const query = thread ? `browser=${browser}&thread=${thread}` : `browser=${browser}`;
  const { token, agent } = await get(`token?${query}`);
  const res = await call(token, agent, "SendStreamingMessage", {
    message: {
      messageId: crypto.randomUUID(),
      role: "ROLE_USER",
      parts: [{ text }],
      ...(thread && { contextId: thread }),
    },
  });
  await answer.follow(res);
}

// An answer still being written when the page closed: show its thread, then the answer as it
// stands, and follow it to the end.
async function resumePending() {
  const task = JSON.parse(localStorage.pending ?? "null");
  if (!task) return;
  await open(task.contextId);

  const answer = new Answer(bubble("assistant pending", "…"));
  answer.task = task;
  answer.resumable = true;
  await answer.follow(null);
}


// --- Page events ---

$("composer").onsubmit = async (event) => {
  event.preventDefault();
  const text = $("text").value.trim();
  if (!text) return;

  $("text").value = "";
  event.submitter.disabled = true;
  try {
    await send(text);
  } catch (err) {
    showError(err);
  } finally {
    event.submitter.disabled = false;
    $("text").focus();
  }
};

$("new").onclick = () => {
  thread = null;

  const hint = document.createElement("p");
  hint.className = "hint";
  hint.textContent = "How can I help?";
  $("messages").replaceChildren(hint);

  listThreads().catch(showError);
  $("text").focus();
};

listThreads().then(resumePending).catch(showError);
