---
tags:
  - AIEngineer
  - mcp
  - fastmcp
---

# 04 - Build MCP Servers with FastMCP (Local + Remote)

> Make your own MCP server in Python with **FastMCP**.
> **Part 1 = Local** (runs on your laptop, stdio). 
> **Part 2 = Remote** (runs on the internet, HTTP, anyone can use it).

---

## Basics
- **MCP SDK** (`pip install "mcp[cli]"`) = Anthropic's official library. Works, but lots of code.
- **FastMCP** (`pip install fastmcp`) = a simpler library on top of it. **Use this one.**

| Decorator | What it is | Who decides to use it |
|-|-|-|
| `@mcp.tool` | a function that **does** something | the **LLM**, on its own |
| `@mcp.resource` | **data to read** (fixed info) | the **app**. In Claude Desktop the **user** attaches it |
| `@mcp.prompt` | a **ready-made prompt** template | the **user** picks it from the menu |
- **Docstring** = the description the LLM reads. **Type hints** = what inputs it expects. Always write both.

### Local vs remote: what changes?
| | Local | Remote |
|-|-|-|
| Runs on | your laptop | a server on the internet |
| Transport | stdio | Streamable HTTP |
| Users | only you | many people at once |
| Speed | fast (same machine) | a bit slower (network) |
| **Code change** | `mcp.run()` | `mcp.run(transport='http', host='0.0.0.0', port=8000)` |
- The tools / resources / prompts code is **the same**. Only the last line changes.
- Big companies' MCP servers (GitHub, Notion...) are almost always **remote**.

### Setup + commands

```bash
pip install fastmcp
```

| Step                                                   | Command                                |
| ------------------------------------------------------ | -------------------------------------- |
| Test in the browser (**MCP Inspector**, needs Node.js) | `fastmcp dev inspector main.py`        |
| Run the server                                         | `fastmcp run main.py`                  |
| Add mcp server to any mcp client                       | via changing config file of the client |
- **Inspector** = Postman for MCP: Connect → Tools → List Tools → pick one → Run Tool.
- The Inspector is only for testing on your laptop. A production Docker image needs **only Python** (no Node.js).

---

# Part 1: Local server

## Example 1: calculator (local)
```Python
from fastmcp import FastMCP

mcp = FastMCP('Calculator')

@mcp.tool
def add(a: float, b: float) -> float:
    """Add two numbers."""
    return a + b

@mcp.tool
def multiply(a: float, b: float) -> float:
    """Multiply two numbers."""
    return a * b

if __name__ == '__main__':
    mcp.run()                    # no transport given = stdio = local
```
- Normal Python function + `@mcp.tool` = an MCP tool. That's all.

---

## Example 2: expense tracker (local, MongoDB)
- Needs MongoDB running on your laptop (`mongodb://localhost:27017`).
- Dates are saved as text `'YYYY-MM-DD'`, so `$gte` / `$lte` compare them correctly.

```Python
from typing import Literal
from fastmcp import FastMCP
from pymongo import MongoClient

mcp = FastMCP('ExpenseTracker')

client = MongoClient('mongodb://localhost:27017')
expenses = client['expense_db']['expenses']        # database → collection


# ---------- TOOLS (the LLM calls these) ----------

@mcp.tool
def add_expense(date: str, amount: float, category: Category, note: str = '') -> str:
    """Add a new expense. date format: YYYY-MM-DD.
    category must be one of: food, transport, bills, education, other.
    Example: cab or fuel -> transport, lunch -> food."""
    expenses.insert_one({'date': date, 'amount': amount, 'category': category, 'note': note})
    return f'Added {amount} for {category} on {date}'


@mcp.tool
def list_expenses(start_date: str, end_date: str) -> list:
    """List all expenses between two dates (YYYY-MM-DD), both included."""
    query = {'date': {'$gte': start_date, '$lte': end_date}}
    result = []
    for doc in expenses.find(query, {'_id': 0}):     # {'_id': 0} = don't return the Mongo id
        result.append(doc)
    return result


@mcp.tool
def total_spent(start_date: str, end_date: str, category: str = '') -> float:
    """Total money spent between two dates. Give a category to total only that category."""
    query = {'date': {'$gte': start_date, '$lte': end_date}}
    if category != '':
        query['category'] = category

    total = 0
    for doc in expenses.find(query):
        total = total + doc['amount']
    return total


# ---------- RESOURCE (fixed data the app / user attaches) ----------

CATEGORIES = {
    'food': ['groceries', 'dining_out', 'snacks'],
    'transport': ['fuel', 'cab', 'bus_train'],
    'bills': ['electricity', 'internet', 'mobile'],
    'education': ['courses', 'books'],
    'other': ['other'],
}

@mcp.resource('expense://categories')
def get_categories() -> dict:
    """The allowed expense categories and their sub-categories."""
    return CATEGORIES


# ---------- PROMPT (a ready-made prompt the user picks) ----------
@mcp.prompt
def monthly_report(month: str) -> str:
    """Make a spending report for a month."""
    return (
        f'Use list_expenses to get all my expenses for {month}. '
        f'Then show: total spent, total per category, the biggest expense, '
        f'and one tip to save money. Show it as a table.'
    )

if __name__ == '__main__':
    mcp.run()
```

---
# Part 2: Remote server

## The only code change
- The code is **exactly the same** as the local server (tools, resources, prompts, all of it). Only the last line changes:
```Python
if __name__ == '__main__':
    mcp.run(transport='http', host='0.0.0.0', port=8000)
```
- `transport='http'` = Streamable HTTP (remote).
- `host='0.0.0.0'` = accept requests from any IP address (not only this laptop).
- `port=8000` → the server URL is `http://<ip>:8000/mcp` (MCP URLs end in `/mcp`).
- Or keep `mcp.run()` and pick it from the command: `fastmcp run main.py --transport http --host 0.0.0.0 --port 8000`.

## Run + test on your laptop
- `python main.py` → the server is live at `http://localhost:8000/mcp`.
- **Inspector**: 2nd terminal → `fastmcp dev inspector main.py` → Transport = **Streamable HTTP** → URL `http://localhost:8000/mcp` → Connect.
- **Python only**: same `Client` script as local, but give it the URL instead of the `mcp` object → `Client('http://localhost:8000/mcp')`. This is also how **your own app** talks to a remote server.

---


# Doubts: who controls what
The MCP spec gives each thing a different **controller**. Every client (Claude Desktop, Cursor, your LangGraph app) follows this:

| Thing        | Controlled by                  | Means                                                                                                   |
| ------------ | ------------------------------ | ------------------------------------------------------------------------------------------------------- |
| **Tool**     | the **model** (LLM)            | the LLM sees the list and calls a tool on its own                                                       |
| **Resource** | the **app** (host / client)    | the app decides when to give it to the LLM. Most apps let the **user user of the mcp client** attach it |
| **Prompt**   | the **user of the mcp client** | the user of the mcp client picks it from a menu / slash command. The LLM never picks it                 |

**1. Does the LLM use a resource on its own? → ❌ No (mostly)**
- The LLM **only sees tools**. A resource is not in the LLM's context until the **app** puts it there.
- In Claude Desktop the user attaches it. In **your own client** (LangGraph) you are the app → read the resource in code and put it in the system prompt every time.

**3. Is a server prompt only for the user? → ✅ Yes**
- A prompt is a **shortcut for the user**: pick it → fill the args → the text is sent as your message. The LLM never picks it by itself.


# FastAPI backend -> MCP



