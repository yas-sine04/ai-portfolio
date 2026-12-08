"""Pont MCP → agent du projet 13 : se connecte à un serveur MCP (sous-processus stdio, vrai protocole),
liste ses outils et les expose à l'agent comme des outils ordinaires (schéma JSON repris tel quel).

Le client MCP est asynchrone et l'agent synchrone : la session vit dans une boucle asyncio sur un fil
dédié, et chaque appel d'outil y est soumis (run_coroutine_threadsafe).

  with MCPToolset.stdio(["meteo-mcp"]) as ts:
      agent = Agent(ChatClient(), ts.tools())
"""
from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time

from mcp import Client, StdioServerParameters

from agent.tools.base import Tool, ToolError


class MCPToolset:
    def __init__(self, server, call_timeout: float = 60.0):
        self._server, self.call_timeout = server, call_timeout
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._client = None
        self._stop: asyncio.Event | None = None
        self.call_log: list[dict] = []          # durée et succès de chaque appel (pour le rapport)

    @classmethod
    def stdio(cls, command: list[str], env: dict | None = None, **kw) -> "MCPToolset":
        params = StdioServerParameters(command=command[0], args=command[1:], env={**os.environ, **(env or {})})
        return cls(params, **kw)

    # ------------------------------------------------------------------ cycle de vie
    def __enter__(self):
        self._thread.start()
        ready = threading.Event()
        self._error = None

        async def hold():
            try:
                async with Client(self._server) as client:
                    self._client, self._stop = client, asyncio.Event()
                    self.server_name = client.server_info.name if client.server_info else "?"
                    self._mcp_tools = (await client.list_tools()).tools
                    ready.set()
                    await self._stop.wait()
            except BaseException as e:   # noqa: BLE001 — remonté au fil principal
                self._error = e
                ready.set()

        self._holder = asyncio.run_coroutine_threadsafe(hold(), self._loop)
        ready.wait(timeout=60)
        if self._error or self._client is None:
            self.__exit__(None, None, None)
            raise RuntimeError(f"connexion au serveur MCP impossible : {self._error!r}")
        return self

    def __exit__(self, *exc):
        if self._stop is not None:
            self._loop.call_soon_threadsafe(self._stop.set)
            try:
                self._holder.result(timeout=10)
            except Exception:  # noqa: BLE001
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout=5)

    # ------------------------------------------------------------------ outils
    def call(self, name: str, arguments: dict) -> str:
        t0 = time.perf_counter()
        fut = asyncio.run_coroutine_threadsafe(self._client.call_tool(name, arguments), self._loop)
        try:
            res = fut.result(timeout=self.call_timeout)
        except TimeoutError:
            fut.cancel()
            self.call_log.append({"tool": name, "ok": False, "s": time.perf_counter() - t0})
            raise ToolError(f"le serveur MCP n'a pas répondu en {self.call_timeout:.0f} s") from None
        text = "\n".join(getattr(c, "text", "") for c in res.content)
        self.call_log.append({"tool": name, "ok": not res.is_error, "s": time.perf_counter() - t0})
        if res.is_error:
            raise ToolError(text.removeprefix(f"Error executing tool {name}: "))
        return text

    def tools(self) -> list[Tool]:
        out = []
        for t in self._mcp_tools:
            schema = {k: v for k, v in t.input_schema.items() if k != "title"}
            out.append(Tool(t.name, t.description or t.name, schema,
                            (lambda name: lambda **kw: self.call(name, kw))(t.name)))
        return out


def meteo_server_command() -> list[str]:
    """Le serveur de ce dépôt, lancé avec l'interpréteur courant (pas besoin qu'il soit dans le PATH)."""
    return [sys.executable, "-m", "meteo_mcp.server"]


if __name__ == "__main__":   # démonstration : liste les outils vus par l'agent
    with MCPToolset.stdio(meteo_server_command()) as ts:
        for tool in ts.tools():
            print(tool.name, "—", json.dumps(tool.parameters, ensure_ascii=False)[:120])
