"""The agent: a LangGraph state machine that runs once per caller utterance.

    START -> agent --(tool calls?)--> tools --(emergency?)--> END
               ^                        |
               +------------------------+   (loop capped at MAX iterations)

- `agent` streams one model call. Text deltas are pushed out immediately through the LangGraph
  stream writer, so the voice pipeline can start speaking before the model has finished.
- `tools` runs tool calls through app/tools.py, which enforces identity checks in code.
- Anything durable (who is verified, what was booked) lives on CallContext, not in graph state,
  so a barge-in that cancels the graph mid-turn cannot corrupt it.

Events yielded to session.py (dicts): text, break, tool, emergency.
"""
from __future__ import annotations

import json
import logging
from contextlib import aclosing
from typing import AsyncIterator, TypedDict

from langgraph.config import get_stream_writer
from langgraph.graph import END, StateGraph

from .config import Settings
from .context import CallContext
from .groq_client import GroqClient, GroqError
from .prompts import build_system_prompt
from .tools import TOOLS, run_tool

log = logging.getLogger("quantum.brain")


class TurnState(TypedDict):
    messages: list[dict]
    iterations: int
    pending: list[dict]


class Brain:
    def __init__(self, groq: GroqClient, settings: Settings, ctx: CallContext):
        self.groq, self.settings, self.ctx = groq, settings, ctx
        self._asked = False  # has a question already been put to the caller in this turn?
        graph = StateGraph(TurnState)
        graph.add_node("agent", self._agent)
        graph.add_node("tools", self._tools)
        graph.set_entry_point("agent")
        graph.add_conditional_edges("agent", self._after_agent, {"tools": "tools", END: END})
        graph.add_conditional_edges("tools", self._after_tools, {"agent": "agent", END: END})
        self.graph = graph.compile()

    async def run_turn(self, history: list[dict], lang_pref: str) -> AsyncIterator[dict]:
        messages = [{"role": "system", "content": build_system_prompt(self.settings, lang_pref, self.ctx)}]
        messages.extend(history[-self.settings.max_history :])
        self.ctx.begin_turn()
        self._asked = False
        state: TurnState = {"messages": messages, "iterations": 0, "pending": []}
        async for event in self.graph.astream(state, stream_mode="custom"):
            yield event

    def _until_first_question(self, delta: str) -> str:
        """Voice rule enforced in code: once Ava has asked the caller a question, she says nothing more
        this turn (tools still run). The caller must answer before anything else is useful, and models
        like to ask the same question again after every tool round."""
        if self._asked:
            return ""
        if "?" in delta:
            self._asked = True
            return delta[: delta.index("?") + 1]
        return delta

    # ------------------------------------------------------------------- nodes
    async def _agent(self, state: TurnState) -> dict:
        write = get_stream_writer()
        text_parts: list[str] = []
        tool_calls: list[dict] = []
        for attempt in range(2):
            try:
                async with aclosing(
                    self.groq.chat_events(state["messages"], tools=TOOLS, temperature=0.2 if attempt == 0 else 0.1)
                ) as stream:
                    async for kind, value in stream:
                        if kind == "text":
                            piece = self._until_first_question(value)
                            if piece:
                                text_parts.append(piece)
                                write({"type": "text", "delta": piece})
                        elif kind == "tool_calls":
                            tool_calls = value
                break
            except GroqError as exc:
                # Llama models occasionally emit a malformed tool call, which Groq rejects with a
                # 400 before streaming anything. One retry at a lower temperature usually fixes it.
                retryable = exc.status == 400 and "tool_use_failed" in str(exc) and not text_parts
                if attempt == 0 and retryable:
                    log.warning("tool_use_failed, retrying once")
                    continue
                raise
        write({"type": "break"})
        message: dict = {"role": "assistant", "content": "".join(text_parts) or None}
        if tool_calls:
            message["tool_calls"] = tool_calls
        return {"messages": state["messages"] + [message], "iterations": state["iterations"] + 1, "pending": tool_calls}

    async def _tools(self, state: TurnState) -> dict:
        write = get_stream_writer()
        messages = list(state["messages"])
        for call in state["pending"]:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            call_key = (name, json.dumps(args, sort_keys=True, ensure_ascii=False))
            if call_key in self.ctx.turn_calls:
                # The model repeated an identical call within one reply. Never run it twice.
                result = {"ok": False, "error": "duplicate_call", "ui": f"Repeated {name} call ignored",
                          "instruction": "You already did exactly this in this reply. Do not call it again. Answer the caller now."}
            else:
                self.ctx.turn_calls.add(call_key)
                result = run_tool(name, args, self.ctx)
            write({"type": "tool", "name": name, "ok": bool(result.get("ok")), "summary": result.get("ui", name),
                   "card": result.get("card")})
            if name == "flag_emergency" and self.ctx.emergency:
                write({"type": "emergency", "category": self.ctx.emergency})
            payload = {k: v for k, v in result.items() if k not in ("ui", "card")}
            messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(payload, ensure_ascii=False)})
        return {"messages": messages, "pending": []}

    # ------------------------------------------------------------------- edges
    def _after_agent(self, state: TurnState) -> str:
        if state["pending"] and state["iterations"] < self.settings.max_tool_iterations:
            return "tools"
        return END

    def _after_tools(self, state: TurnState) -> str:
        return END if self.ctx.emergency else "agent"
