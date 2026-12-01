---
tags:
  - AIEngineer
  - mcp
---

# 03 - The What: MCP Architecture

## Final picture
```
User ──► HOST (AI app + LLM)
           ├── Client 1 ──(stdio)──────► Local server  (filesystem)
           ├── Client 2 ──(HTTP + SSE)─► Remote server (GitHub)
           └── Client 3 ──(HTTP + SSE)─► Remote server (Slack)

Each server offers: Tools · Resources · Prompts
All messages: JSON-RPC 2.0
```

## Host, Client, Server
| Part | What it is | Example |
|-|-|-|
| **Host** | the AI app the user talks to (has the LLM) | Claude Desktop, Cursor, your LangGraph bot |
| **Client** | the helper inside the host that talks MCP to **one** server | one per server |
| **Server** | exposes the capabilities of a service | GitHub, Slack, Drive, filesystem |

- The host **never talks to a server directly**. It always goes through a client.
- **Client ↔ server = 1 : 1**. Three servers = three clients.
- Analogy: phone = host, **SIM = client**, network (Airtel / Jio) = server. Dual SIM = 2 networks.

### Flow: "any new commits on my repo?"
1. User → host → LLM. The LLM says it doesn't know, so it should ask the GitHub server.
2. Host → client: a high-level request ("get recent commits").
3. The client turns it into an **MCP request** → server.
4. The server does the work → sends an MCP response → the client translates it for the host.
5. Host → LLM (now has the data) → answer → user.

### Why one client per server
- **Decoupling**: the GitHub line breaking doesn't affect Slack or Drive. Servers can be called **in parallel**.
- **Scalability**: add a server = add a client.

---

## Primitives (what a server offers)
| Primitive     | What                                          | GitHub example                          |
| ------------- | --------------------------------------------- | --------------------------------------- |
| **Tools**     | **actions** / dynamic data                    | list commits, create issue, count repos |
| **Resources** | **static**, read-only data                    | a repo's README, a DB schema            |
| **Prompts**   | ready **prompt templates** that guide the LLM | "issue report" template                 |

- Prompt example: without a template, the LLM writes a vague issue ("login button doesn't work"). With the server's `issue_report` prompt, it writes title + steps to reproduce + expected + actual + environment.

### Standard methods
| Primitive | Methods                                                                                                                         |
| --------- | ------------------------------------------------------------------------------------------------------------------------------- |
| Tools     | `tools/list` (what tools do you have?), `tools/call` (run this tool with these args)                                            |
| Resources | `resources/list`, `resources/read`, `resources/subscribe`, `resources/unsubscribe` (notified on changes->used for notification) |
| Prompts   | `prompts/list`, `prompts/get`                                                                                                   |

---

## Data layer = the language (JSON-RPC 2.0)
- **RPC** = call a function on another machine as if it were local. JSON-RPC = RPC written as JSON.
```json
// request
{ "jsonrpc": "2.0", "method": "add", "params": [2, 3], "id": 1 }
// response (same id)
{ "jsonrpc": "2.0", "result": 5, "id": 1 }
// error
{ "jsonrpc": "2.0", "error": { "code": -32601, "message": "Method not found" }, "id": 1 }
```

### MCP messages
```json
// discover tools
{ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }

// call a tool
{ "jsonrpc": "2.0", "id": 2, "method": "tools/call",
  "params": { "name": "list_issues", "arguments": { "owner": "nitish", "repo": "mcp-demo" } } }

// read a resource
{ "jsonrpc": "2.0", "id": 4, "method": "resources/read",
  "params": { "uri": "file:///repo/README.md" } }

// notification: NO id, no reply expected
{ "jsonrpc": "2.0", "method": "notifications/resources/updated",
  "params": { "uri": "file:///repo/README.md" } }
```
- **Request** → must get a response (matched by `id`). **Notification** → fire and forget (no `id`).
- **Batching**: send a list of requests at once → get a list of responses.

### Why JSON-RPC and not REST
| JSON-RPC | REST |
|-|-|
| **lightweight**: tiny JSON, no headers or metadata | heavy HTTP headers |
| **bidirectional**: the server can send requests too | client → server only |
| **transport agnostic**: stdio, HTTP, WebSocket... | HTTP only (no good for local servers) |
| **batching** | one request at a time |
| **notifications** | always request → response |

---

## Transport layer = how messages travel
| Server type | Runs where | Transport |
|-|-|-|
| **Local** | the same machine as the host (filesystem server) | **stdio** |
| **Remote** | another machine / the internet (GitHub server) | **HTTP + SSE** (now called "Streamable HTTP" in the spec) |

### stdio (local)
1. The host launches the server as a **subprocess** → parent-child link → the host controls the server's stdin / stdout.
2. The client writes JSON-RPC into the server's **stdin**.
3. The server reads it, does the work, writes the reply to **stdout**.
- Same as `python hello.py` in a terminal: you type into stdin, it prints to stdout.
- ✅ very fast (same machine) · ✅ secure (no network port) · ✅ simple (every language has stdio).

### HTTP + SSE (remote)
- The client sends an **HTTP POST** with the JSON-RPC message in the body. Normal HTTP auth works (API keys, tokens).
- **SSE (Server-Sent Events)**: the server can **stream many messages** over one open connection → good for long tasks and live updates.

### The key design idea
- Data layer (JSON-RPC) and transport (stdio / HTTP) are **separate**. Change the transport and the messages stay the same.
