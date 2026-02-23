"""
MCP Client for consuming external MCP tools.
Allows the compliance agent to use external tools like web search.
"""

import asyncio
import json
import subprocess
import logging
from typing import Any, Dict, List, Optional
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class MCPTool:
    """Represents an available MCP tool."""
    name: str
    description: str
    input_schema: Dict[str, Any]
    server_name: str


class MCPClient:
    """Client for connecting to MCP servers and invoking their tools."""
    
    def __init__(self):
        self.servers: Dict[str, Dict[str, Any]] = {}
        self.tools: Dict[str, MCPTool] = {}
    
    async def connect_server(
        self,
        name: str,
        command: str,
        args: List[str] = None,
        env: Dict[str, str] = None
    ) -> bool:
        """
        Connect to an MCP server.
        
        Args:
            name: Unique name for this server connection
            command: Command to run the server (e.g., 'npx', 'python')
            args: Arguments for the command
            env: Environment variables
        
        Returns:
            True if connected successfully
        """
        try:
            process = await asyncio.create_subprocess_exec(
                command,
                *(args or []),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env
            )
            
            self.servers[name] = {
                "process": process,
                "command": command,
                "args": args
            }
            
            # Initialize the server
            response = await self._send_request(name, "initialize", {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {
                    "name": "compliance-audit-agent",
                    "version": "1.0.0"
                }
            })
            
            if response and "result" in response:
                # Fetch available tools
                await self._fetch_tools(name)
                logger.info(f"Connected to MCP server: {name}")
                return True
            
            return False
            
        except Exception as e:
            logger.error(f"Failed to connect to MCP server {name}: {e}")
            return False
    
    async def _send_request(
        self,
        server_name: str,
        method: str,
        params: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """Send a JSON-RPC request to an MCP server."""
        if server_name not in self.servers:
            raise ValueError(f"Server {server_name} not connected")
        
        process = self.servers[server_name]["process"]
        
        request = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params or {}
        }
        
        try:
            request_bytes = (json.dumps(request) + "\n").encode()
            process.stdin.write(request_bytes)
            await process.stdin.drain()
            
            response_line = await asyncio.wait_for(
                process.stdout.readline(),
                timeout=30.0
            )
            
            if response_line:
                return json.loads(response_line.decode())
            return None
            
        except asyncio.TimeoutError:
            logger.error(f"Request to {server_name} timed out")
            return None
        except Exception as e:
            logger.error(f"Request to {server_name} failed: {e}")
            return None
    
    async def _fetch_tools(self, server_name: str):
        """Fetch available tools from a server."""
        response = await self._send_request(server_name, "tools/list")
        
        if response and "result" in response:
            for tool_def in response["result"].get("tools", []):
                tool = MCPTool(
                    name=tool_def["name"],
                    description=tool_def.get("description", ""),
                    input_schema=tool_def.get("inputSchema", {}),
                    server_name=server_name
                )
                self.tools[f"{server_name}/{tool.name}"] = tool
    
    def get_available_tools(self) -> List[MCPTool]:
        """Get all available tools from connected servers."""
        return list(self.tools.values())
    
    async def call_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        server_name: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Call an MCP tool.
        
        Args:
            tool_name: Name of the tool to call
            arguments: Arguments to pass to the tool
            server_name: Optional server name if tool_name is ambiguous
        
        Returns:
            Tool execution result
        """
        # Find the tool
        if server_name:
            full_name = f"{server_name}/{tool_name}"
        else:
            # Find first matching tool
            matching = [k for k in self.tools.keys() if k.endswith(f"/{tool_name}")]
            if not matching:
                raise ValueError(f"Tool not found: {tool_name}")
            full_name = matching[0]
        
        if full_name not in self.tools:
            raise ValueError(f"Tool not found: {full_name}")
        
        tool = self.tools[full_name]
        
        response = await self._send_request(
            tool.server_name,
            "tools/call",
            {"name": tool_name, "arguments": arguments}
        )
        
        if response and "result" in response:
            return response["result"]
        elif response and "error" in response:
            raise Exception(response["error"].get("message", "Unknown error"))
        
        return {"error": "No response from server"}
    
    async def disconnect_all(self):
        """Disconnect from all servers."""
        for name, server in self.servers.items():
            try:
                process = server["process"]
                # Send shutdown
                await self._send_request(name, "shutdown")
                process.terminate()
                await process.wait()
            except Exception as e:
                logger.warning(f"Error disconnecting from {name}: {e}")
        
        self.servers.clear()
        self.tools.clear()


# Convenience functions for common MCP tools

async def web_search(query: str, client: MCPClient = None) -> str:
    """
    Perform a web search using an MCP web search tool.
    
    Args:
        query: Search query
        client: MCP client (will create one if not provided)
    
    Returns:
        Search results as text
    """
    if client is None:
        client = MCPClient()
        # Connect to a web search MCP server (example: Brave search)
        await client.connect_server(
            "web-search",
            "npx",
            ["-y", "@anthropic/mcp-server-brave-search"]
        )
    
    try:
        result = await client.call_tool("brave_web_search", {"query": query})
        if result.get("content"):
            return result["content"][0].get("text", "")
        return ""
    except Exception as e:
        logger.error(f"Web search failed: {e}")
        return ""


async def fetch_url(url: str, client: MCPClient = None) -> str:
    """
    Fetch content from a URL using an MCP fetch tool.
    
    Args:
        url: URL to fetch
        client: MCP client
    
    Returns:
        Page content as text
    """
    if client is None:
        client = MCPClient()
        await client.connect_server(
            "fetch",
            "npx",
            ["-y", "@anthropic/mcp-server-fetch"]
        )
    
    try:
        result = await client.call_tool("fetch", {"url": url})
        if result.get("content"):
            return result["content"][0].get("text", "")
        return ""
    except Exception as e:
        logger.error(f"URL fetch failed: {e}")
        return ""
