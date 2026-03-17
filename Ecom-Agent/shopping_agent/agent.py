"""Web entry point for the shopping agent with a simple landing page UI."""

import asyncio
import os
import sys
from pathlib import Path
from typing import Any, Dict

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()
from browser_use import Agent, ChatGroq
from browser_use.agent.prompts import AgentMessagePrompt as _AgentMessagePrompt
from browser_use.tools.service import Tools


class Config:
    """Configuration values for the shopping agent."""

    GROQ_MODEL = "openai/gpt-oss-120b"  # Supports structured output required by browser-use
    GROQ_TEMPERATURE = 0.1
    DEFAULT_SITE_URL = "https://www.amazon.in/"
    DEFAULT_QUANTITY = 1


def create_groq_llm() -> ChatGroq:
    """Create and configure Groq LLM with optimal settings for web automation."""

    return ChatGroq(
        model=Config.GROQ_MODEL,
        temperature=Config.GROQ_TEMPERATURE,
        api_key=os.getenv("GROQ_API_KEY"),
    )


groq_llm = create_groq_llm()

# Reduce DOM text length per step to stay within Groq TPM quotas
if not hasattr(_AgentMessagePrompt, "_shopping_agent_max_length_patch"):
    _original_prompt_init = _AgentMessagePrompt.__init__

    def _patched_prompt_init(self, *args, **kwargs):
        max_len = kwargs.get("max_clickable_elements_length", 40000)
        kwargs["max_clickable_elements_length"] = min(max_len, 1500)
        _original_prompt_init(self, *args, **kwargs)

    _AgentMessagePrompt.__init__ = _patched_prompt_init
    _AgentMessagePrompt._shopping_agent_max_length_patch = True

# Limit toolset to browser actions only to avoid unnecessary file operations
browser_tools = Tools(
    exclude_actions=["write_file", "append_file", "read_file", "list_files", "create_file", "extract"],
    display_files_in_done_text=False,
)


def build_task(product_query: str, site_url: str, quantity: int, notes: str) -> str:
    """Compose the agent task block based on the user request."""

    notes_line = notes.strip() or "None"
    return f"""
Goal: Add a single product to the shopping cart and summarise the action.

Site: {site_url} (stay in the existing browser session; no login expected).

Product query: "{product_query}" with desired quantity {quantity}.

Steps:
1. Dismiss any location or sign-in pop-ups so the page remains usable.
2. Search for "{product_query}" using the site search.
3. Open the first relevant sponsored or organic result in the current tab.
4. Add that product to the cart with quantity {quantity} and stop; do not continue to checkout or add other items.

User notes: {notes_line}

Rules:
- Do not create or edit local files.
- Keep browsing minimal; stay focused on the search→open→add flow.
- If the product cannot be added, explain why in the final summary instead of looping.

Final output: state whether the item was added, include the product name and price shown, or explain the failure reason.
"""


def extract_final_output(agent_result: Any) -> str:
    """Best-effort extraction of the agent's final response."""

    if agent_result is None:
        return "Agent finished with no response."

    for attr in ("final_response", "response", "output", "result", "summary"):
        value = getattr(agent_result, attr, None)
        if value:
            return str(value)

    if isinstance(agent_result, (list, tuple)):
        return "\n".join(str(item) for item in agent_result)

    return str(agent_result)


async def run_shopping_agent(task: str) -> Dict[str, Any]:
    """Create and execute the shopping agent for a given task."""

    agent = Agent(
        task=task,
        llm=groq_llm,
        tools=browser_tools,
        max_actions_per_step=3,
        think_timeout=30,
        action_timeout=60,
        use_thinking=False,
        max_history_items=6,
        include_attributes=[],
    )

    result = await agent.run()
    final_output = extract_final_output(result)
    return {"final_output": final_output, "raw_result": str(result)}


app = FastAPI(title="Shopping Agent", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

LANDING_PAGE = Path(__file__).with_name("preview.html")


@app.get("/")
async def serve_landing_page():
    """Return the landing page for users to interact with the agent."""

    if not LANDING_PAGE.exists():
        raise HTTPException(status_code=500, detail="Landing page not found.")

    return FileResponse(LANDING_PAGE)


@app.get("/health")
async def health_check() -> Dict[str, str]:
    """Simple health endpoint for readiness probes."""

    return {"status": "ok"}


@app.post("/run-agent")
async def run_agent(request: Request):
    """Trigger the agent run based on user-provided inputs."""

    payload = await request.json()
    product_query = str(payload.get("productQuery") or payload.get("product_query") or "").strip()
    if len(product_query) < 3:
        raise HTTPException(status_code=422, detail="Product description must be at least 3 characters.")

    site_url = str(payload.get("siteUrl") or payload.get("site_url") or Config.DEFAULT_SITE_URL).strip()
    if not site_url.startswith("http"):
        raise HTTPException(status_code=422, detail="Site URL must include http or https.")

    quantity_value = payload.get("quantity", Config.DEFAULT_QUANTITY)
    try:
        quantity = max(1, int(quantity_value))
    except (TypeError, ValueError):
        quantity = Config.DEFAULT_QUANTITY

    notes = str(payload.get("notes") or "").strip()

    task = build_task(product_query=product_query, site_url=site_url, quantity=quantity, notes=notes)

    try:
        agent_result = await run_shopping_agent(task)
    except Exception as exc:  # noqa: BLE001 - surface agent failures
        raise HTTPException(status_code=500, detail=f"Agent execution failed: {exc}") from exc

    return JSONResponse(
        {
            "status": "success",
            "summary": agent_result["final_output"],
            "task": task,
        }
    )


if __name__ == "__main__":
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsProactorEventLoopPolicy())

    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run(app, host="0.0.0.0", port=port)