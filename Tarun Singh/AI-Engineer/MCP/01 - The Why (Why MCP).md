---
tags:
  - AIEngineer
  - mcp
---

# 01 - The Why: Why MCP Exists

## MCP in one picture
```
AI chatbot (CLIENT) ──MCP──► GitHub server
                    ──MCP──► Drive server
                    ──MCP──► Slack server
```
- **Client** = your AI app (Claude Desktop, Cursor, your own bot). **Server** = the service (GitHub, Drive, Slack).
- They talk in one language: **MCP**. SDKs exist for both sides (client SDK, server SDK).

|                            | Function calling                  | MCP                                                                     |
| -------------------------- | --------------------------------- | ----------------------------------------------------------------------- |
| Server side                | the company's API                 | MCP server (same company's API inside)                                  |
| Client side                | **you write a function per tool** | **nothing**: just a config                                              |
| Who does the heavy lifting | both sides                        | the **server** (business logic, auth, rate limits, data format, errors) |

## Benefits
1. **N × M (in function calling)→ N + M (in mcp)** integrations, and the service provider writes the server.
2. **No maintenance** on the client side. API changes are the server's problem.
3. **Less cost + time**: connect 10 ready-made servers on day one.
4. **Better security**: all connections and keys sit in **one JSON config**, easy to audit.
```json
{
  "mcpServers": {
    "github": { "command": "...", "env": { "GITHUB_PERSONAL_ACCESS_TOKEN": "..." } },
    "notion": { "command": "...", "env": { "NOTION_API_KEY": "..." } }
  }
}
```
