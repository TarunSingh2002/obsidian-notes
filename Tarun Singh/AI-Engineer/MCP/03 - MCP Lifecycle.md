---
tags:
  - AIEngineer
  - mcp
---

# 04 - MCP Lifecycle

> The step-by-step rulebook for one **session** (one continuous client ↔ server connection, e.g. from opening Claude Desktop until you close it).
> 3 phases: **Initialization → Operation → Shutdown**, plus some special cases.

---

## Phase 1: Initialization (handshake)
- It **must be the first interaction**. It checks the **protocol version** and exchanges **capabilities**.

```json
// 1. client → server: initialize request
{ "jsonrpc": "2.0", "id": 0, "method": "initialize",
  "params": {
    "protocolVersion": "2025-06-18",
    "capabilities": { "roots": {}, "sampling": {} },
    "clientInfo": { "name": "claude-ai", "version": "0.1.0" } } }

// 2. server → client: response (same id)
{ "jsonrpc": "2.0", "id": 0,
  "result": {
    "protocolVersion": "2025-06-18",
    "capabilities": { "tools": { "listChanged": true }, "resources": { "subscribe": true } },
    "serverInfo": { "name": "secure-filesystem-server", "version": "0.2.0" } } }

// 3. client → server: initialized notification (no id) → session is live
{ "jsonrpc": "2.0", "method": "notifications/initialized" }
```

**Rules:**
- The client sends nothing except **pings** before the server answers `initialize`.
- The server sends nothing except **pings + logging** before it gets `initialized`.

### Version negotiation
- The server replies with a different version → the client checks its list of supported versions.
- Supported → send `initialized`. Not supported → **disconnect**.

### Capability negotiation
| Client capabilities | What |
|-|-|
| **roots** | gives the server access to a base folder (e.g. Cursor's project folder) |
| **sampling** | the server can ask the **client's LLM** to do AI work (e.g. summarize 1,000 docs) |
| **elicitation** | the server can ask the client for missing info (e.g. "I need the API key") |

| Server capabilities | What |
|-|-|
| **tools** | actions |
| **resources** | static data |
| **prompts** | templates |
| **logging** | sends log messages to the client (progress of a long task) |

| Sub-capability | What |
|-|-|
| `listChanged` | the server notifies when tools / resources / prompts are added or removed |
| `subscribe` | the client gets notified when a resource it subscribed to changes |

---

## Phase 2: Operation
- Only use the **negotiated version** and the **negotiated capabilities**.

**a) Capability discovery** (runs automatically right after init, often as a batch)
```json
{ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }
{ "jsonrpc": "2.0", "id": 2, "method": "prompts/list" }
{ "jsonrpc": "2.0", "id": 3, "method": "resources/list" }
```
- The server returns each tool with its name, description and `inputSchema`. The host stores the list.
- Asking for something the server doesn't have → `-32601 Method not found` (seen in the demo for prompts and resources).

**b) Tool calling** (when the user asks something)
```json
{ "jsonrpc": "2.0", "id": 5, "method": "tools/call",
  "params": { "name": "read_file", "arguments": { "path": "/Users/me/Desktop/hello.py" } } }
```
- Demo ("what's in hello.py?"): `list_allowed_directories` → Desktop → `read_file` → contents → Claude shows them.

---

## Phase 3: Shutdown
- Usually started by the **client**. **No JSON-RPC message**; the **transport** handles it.

| Transport | Client closes | Server closes (rare) |
|-|-|-|
| **stdio** | 1. close the server's **stdin**, wait · 2. still alive → **SIGTERM** (polite) · 3. still alive → **SIGKILL** (forced) | the server closes its stdout and exits |
| **HTTP** | close the HTTP connection | the server drops the connection → the client must handle it (clean up, **reconnect**) |
- Demo: closing Claude Desktop → the log shows `Server transport closed`.

---
 
## Special cases
### Ping (is the other side alive?)
```json
{ "jsonrpc": "2.0", "id": "123", "method": "ping" }
{ "jsonrpc": "2.0", "id": "123", "result": {} }
```
- Either side can send it. Use it before init finishes, and **periodically during long tasks** so an OS / proxy / firewall doesn't silently drop an idle connection.

### Error handling (JSON-RPC error object)
```json
{ "jsonrpc": "2.0", "id": 2, "error": { "code": -32602, "message": "Missing required field: repo", "data": {} } }
```
- `data` is optional (debug info).

| Code | Meaning |
|-|-|
| -32700 | parse error (invalid JSON) |
| -32600 | invalid request |
| -32601 | method not found |
| -32602 | invalid params (wrong / missing args) |
| -32603 | internal error |
| -32000 and up | server-defined (auth failed, rate limit, quota...) |
- Where errors happen: version mismatch, a method that wasn't negotiated, bad args, the server crashing, a timeout, malformed JSON.

### Timeout + cancellation
- Set a **per-request timeout** in the client SDK (e.g. 30 s) → stop waiting forever, free resources, tell the user.
- When it times out, the client sends:
```json
{ "jsonrpc": "2.0", "method": "notifications/cancelled",
  "params": { "requestId": 7, "reason": "Timeout exceeded (30s)" } }
```
- The server stops processing and sends no reply.

### Progress notifications (long tasks)
```json
// client request with a progress token in _meta
{ "jsonrpc": "2.0", "id": 8, "method": "tools/call",
  "params": { "name": "search_code", "arguments": { "repo": "my-repo" },
              "_meta": { "progressToken": "token-7" } } }

// server → client, many times
{ "jsonrpc": "2.0", "method": "notifications/progress",
  "params": { "progressToken": "token-7", "progress": 60, "total": 100,
              "message": "Searched 600/1000 files" } }
```
- The user sees live progress (like a deep-research progress bar).

---

## Cheat sheet
| Step | Message |
|-|-|
| Handshake | `initialize` → response → `notifications/initialized` |
| Discover | `tools/list`, `resources/list`, `prompts/list` |
| Use | `tools/call`, `resources/read`, `prompts/get` |
| Alive? | `ping` |
| Cancel | `notifications/cancelled` |
| Progress | `notifications/progress` (needs a `progressToken`) |
| End | close stdin → SIGTERM → SIGKILL (stdio) / close HTTP |
- Has an `id` = a request (needs a reply). No `id` = a notification.
