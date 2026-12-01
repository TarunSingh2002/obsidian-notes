---
tags:
  - AIEngineer
  - langgraph
  - mcp
---

# MCP Client in LangGraph

> Replace hand-written tools with **MCP servers**. The chatbot side only keeps a small **config**; all the tool code lives on the server.
> Code: [chatbot-in-langgraph](https://github.com/campusx-official/chatbot-in-langgraph) → `langgraph_mcp_backend.py`, `streamlit_frontend_mcp.py`
> Before: [[Tool Calling]]

---

## Why MCP (problem with normal tools)
- MCP = a **standard way to connect tools** to an LLM app. Think of it as "tools, but better".
- Normal custom tool (e.g. GitHub "list pull requests"): you write the URL, token, headers, and JSON parsing yourself.
- **Brittle:** GitHub changes its API (`/pulls` → `/pull_requests`, `title` → `title_name`) → your tool breaks → you read their docs and fix your code.
- With 10 tools per service × 5 chatbots × many services (Gmail, Slack, Jira) = an **N × M maintenance problem**.

| | Normal tools | MCP |
|-|-|-|
| Tool code lives | inside your chatbot | on the **MCP server** |
| Client side | full tool code | only a **config** (command / URL) |
| Server API changes | you fix every chatbot | **nothing changes** on your side |
| New tool added on server | you write it | appears automatically (`get_tools()`) |

- **Client** = your chatbot. **Server** = the side that has the tools.
- This lesson covers only the **client**. Servers are built with **FastMCP** (not LangGraph).
- You can **mix** normal tools and MCP tools in one chatbot.

---

## Step 1: make the chatbot async
- The MCP client library (`langchain-mcp-adapters`) works **only async**, so convert the graph first.
- What changes:
  - Custom nodes → `async def` + `await llm.ainvoke(...)`.
  - `chatbot.invoke` → `await chatbot.ainvoke`.
  - Run it with `asyncio.run(main())`.
- `ToolNode` is already async inside, so you don't touch it.

```Python
import asyncio

async def chat_node(state: ChatState):
    response = await llm_with_tools.ainvoke(state['messages'])   # ainvoke, not invoke
    return {'messages': [response]}

def build_graph():
    graph = StateGraph(ChatState)
    graph.add_node('chat_node', chat_node)
    graph.add_node('tools', ToolNode(tools))
    graph.add_edge(START, 'chat_node')
    graph.add_conditional_edges('chat_node', tools_condition)
    graph.add_edge('tools', 'chat_node')
    return graph.compile()

async def main():
    chatbot = build_graph()
    result = await chatbot.ainvoke({'messages': [HumanMessage(content='Find 132354 % 23')]})
    print(result['messages'][-1].content)

if __name__ == '__main__':
    asyncio.run(main())
```

---

## Step 2: replace the tool with an MCP client
```bash
pip install langchain-mcp-adapters      # uv add langchain-mcp-adapters
```
```Python
from langchain_mcp_adapters.client import MultiServerMCPClient

client = MultiServerMCPClient(
    {
        'arith': {                                    # local server (on my machine)
            'transport': 'stdio',
            'command': 'python',
            'args': ['/path/to/mcp-math-server/main.py'],
        },
        'expense': {                                  # remote server (deployed)
            'transport': 'streamable_http',           # if it fails, try 'sse'
            'url': 'https://splendid-gold-dingo.fastmcp.app/mcp',
        },
    }
)

async def build_graph():                              # now async, because of await
    tools = await client.get_tools()                  # fetch ALL tools from ALL servers
    print(tools)                                      # add, subtract, ..., add_expense, list_expenses, summarize

    llm_with_tools = llm.bind_tools(tools)
    # ... same graph code as Step 1 ...

async def main():
    chatbot = await build_graph()                     # ⚠ await it now
    ...
```

| Server type | Where | `transport` | You give |
|-|-|-|-|
| **Local** | your machine | `stdio` | `command` + `args` (the client starts the server itself) |
| **Remote** | deployed online | `streamable_http` | `url` |

- **Multi**ServerMCPClient = add more servers by adding more keys to the dict. That's it.
- `get_tools()` returns normal LangChain tools, so `bind_tools` and `ToolNode` work the same way.
- No expense-tracker code exists in the chatbot, yet it can add and list expenses.

---

## The math server (FastMCP, for reference)
```Python
from fastmcp import FastMCP

mcp = FastMCP('arith')

@mcp.tool()
async def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

# subtract, multiply, divide, power, modulus ... same pattern

if __name__ == '__main__':
    mcp.run()          # stdio by default
```

---

## Full chatbot (Streamlit + SQLite + MCP)
- **The problem:** these 4 parts don't agree on sync vs async.

| Part | Sync / async |
|-|-|
| MCP client | **async only** |
| LangGraph | both |
| SQLite checkpointer | sync → switch to **async** (`aiosqlite` + `AsyncSqliteSaver`) |
| Streamlit | **sync** (the hard part, hence the hacky code) |

### Backend changes (`langgraph_mcp_backend.py`)
1. **One background event loop** in a thread. All async work runs on it, and sync code (Streamlit) waits for the result.
```Python
import asyncio
import threading

_ASYNC_LOOP = asyncio.new_event_loop()
_ASYNC_THREAD = threading.Thread(target=_ASYNC_LOOP.run_forever, daemon=True)
_ASYNC_THREAD.start()

def submit_async_task(coro):                 # schedule it, don't wait (used for streaming)
    return asyncio.run_coroutine_threadsafe(coro, _ASYNC_LOOP)

def run_async(coro):                         # schedule it AND wait for the result
    return submit_async_task(coro).result()
```
2. **Mix normal tools + MCP tools:**
```Python
def load_mcp_tools():
    try:
        return run_async(client.get_tools())
    except Exception:
        return []                            # a server is down → chatbot still works

mcp_tools = load_mcp_tools()
tools = [search_tool, get_stock_price, *mcp_tools]

if tools:
    llm_with_tools = llm.bind_tools(tools)
else:
    llm_with_tools = llm
```
3. **Async checkpointer:**
```Python
import aiosqlite
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

async def _init_checkpointer():
    conn = await aiosqlite.connect(database='chatbot.db')
    return AsyncSqliteSaver(conn)

checkpointer = run_async(_init_checkpointer())
chatbot = graph.compile(checkpointer=checkpointer)
```
4. **Async helper** to list threads (`checkpointer.alist`, wrapped with `run_async`):
```Python
async def _alist_threads():
    all_threads = set()
    async for checkpoint in checkpointer.alist(None):
        all_threads.add(checkpoint.config['configurable']['thread_id'])
    return list(all_threads)

def retrieve_all_threads():
    return run_async(_alist_threads())
```

### Frontend change (`streamlit_frontend_mcp.py`)
- `chatbot.stream` → **`chatbot.astream`**, run on the backend loop.
- Chunks go back to Streamlit through a **queue**, so `st.write_stream` (sync) can still read them.
```Python
import queue

def ai_only_stream():
    event_queue = queue.Queue()

    async def run_stream():
        try:
            async for message_chunk, metadata in chatbot.astream(
                {'messages': [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode='messages',
            ):
                event_queue.put((message_chunk, metadata))
        except Exception as exc:
            event_queue.put(('error', exc))
        finally:
            event_queue.put(None)                 # signal: done

    submit_async_task(run_stream())               # start it on the backend loop

    while True:
        item = event_queue.get()                  # wait for the next chunk
        if item is None:
            break
        message_chunk, metadata = item
        if message_chunk == 'error':
            raise metadata
        if isinstance(message_chunk, AIMessage):
            yield message_chunk.content

ai_message = st.write_stream(ai_only_stream())
```
- **Production tip:** Streamlit isn't async. For real apps use **FastAPI** (backend) + React / Next.js (frontend).

---

## Cheat sheet
| What you want | Code |
|-|-|
| Install | `pip install langchain-mcp-adapters` |
| Client | `MultiServerMCPClient({...})` |
| Local server | `'transport': 'stdio', 'command': 'python', 'args': [path]` |
| Remote server | `'transport': 'streamable_http', 'url': ...` |
| Get the tools | `tools = await client.get_tools()` |
| Async node | `async def` + `await llm.ainvoke(...)` |
| Run the graph | `await chatbot.ainvoke(...)` / `chatbot.astream(...)` |
| Async SQLite | `AsyncSqliteSaver(await aiosqlite.connect('chatbot.db'))` |

**Remember:**
- MCP = tool code on the **server**, only config on the **client** → server changes don't break you.
- The MCP adapter is **async only** → make the nodes, invoke, stream and checkpointer async.
- `await` works only inside `async def`. If `build_graph` became async, `await build_graph()`.
- You can mix normal tools and MCP tools in one list.
- Wrap `get_tools()` in try/except so one dead server doesn't kill the app.
