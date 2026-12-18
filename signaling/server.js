require("dotenv").config();
const http = require("http");
const WebSocket = require("ws");

const port = Number(process.env.PORT || 3001);
const peers = new Map();

const server = http.createServer((req, res) => {
  res.setHeader("Content-Type", "application/json");
  if (req.url === "/health") return res.end(JSON.stringify({ ok: true }));
  res.statusCode = 404;
  res.end(JSON.stringify({ error: "not found" }));
});

const wss = new WebSocket.Server({ server });

function send(ws, payload) {
  if (ws.readyState === WebSocket.OPEN) ws.send(JSON.stringify(payload));
}

wss.on("connection", (ws) => {
  let peerId = null;
  ws.isAlive = true;
  ws.on("pong", () => { ws.isAlive = true; });

  ws.on("message", (raw) => {
    let message;
    try { message = JSON.parse(raw.toString()); } catch { return; }

    if (message.type === "register") {
      peerId = String(message.peerId || "").slice(0, 64);
      if (!peerId) return send(ws, { type: "error", message: "peerId required" });
      peers.set(peerId, ws);
      send(ws, { type: "registered", peerId });
      return;
    }

    if (peerId) message.from = peerId;
    if (message.to) {
      const target = peers.get(String(message.to));
      if (target) send(target, message);
      else if (peerId) send(ws, { type: "peer-unavailable", peerId: message.to });
    }
  });

  ws.on("close", () => {
    if (peerId) peers.delete(peerId);
  });
});

setInterval(() => {
  wss.clients.forEach((ws) => {
    if (!ws.isAlive) return ws.terminate();
    ws.isAlive = false;
    ws.ping();
  });
}, 30000);

server.listen(port, "0.0.0.0", () => {
  console.log(`VoiceMorph signaling server listening on http://0.0.0.0:${port}`);
});
