import express from "express";
import { McpServer } from "@modelcontextprotocol/sdk/server/mcp.js";
import { StreamableHTTPServerTransport } from "@modelcontextprotocol/sdk/server/streamableHttp.js";
import { z } from "zod";

const mcpServer = new McpServer({
  name: "Mcp server",
  version: "1.0.0",
});

mcpServer.registerTool(
  "addition",

  {
    title: "addition",
    description: "add two numbers",
    inputSchema: {
      a: z.number().describe("first number"),
      b: z.number().describe("Second number"),
    },
    outputSchema: {
      lt: z.number().describe("End result"),
    },
  },
  async ({ a, b }) => {
    const output = { result: a + b };
    return {
      content: [{ type: "text", text: JSON.stringify(output) }],
      structuredContent: output,
    };
  }
);

mcpServer.registerTool(
  "substraction",

  {
    title: "substract",
    description: "substract  two numbers",
    inputSchema: {
      a: z.number().describe("first number"),
      b: z.number().describe("Second number"),
    },
    outputSchema: {
      lt: z.number().describe("End result"),
    },
  },
  async ({ a, b }) => {
    const output = { result: a - b };
    return {
      content: [{ type: "text", text: JSON.stringify(output) }],
      structuredContent: output,
    };
  }
);

const app = express();

app.use(express.json());

app.use("/mcp", async (req, res) => {
  const transport = new StreamableHTTPServerTransport({
    sessionIdGenerator: undefined,
    enableJsonResponse: true,
  });

  res.on("close", () => {
    transport.close();
  });

  await mcpServer.connect(transport);
  await transport.handleRequest(req, res, req.body);
});

const port = parseInt(process.env.PORT || "3000");
app
  .listen(port, () => {
    console.log(`Demo MCP Server running on http://localhost:${port}/mcp`);
  })
  .on("error", (error) => {
    console.error("Server error:", error);
    process.exit(1);
  });
