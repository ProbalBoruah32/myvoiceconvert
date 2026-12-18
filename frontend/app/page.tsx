"use client";

import { useEffect, useRef, useState } from "react";

type Model = { id: string; name: string; filename: string; description?: string; license?: string; sample_rate?: number };

export default function Home() {
  const [tab, setTab] = useState("Dashboard");
  const [models, setModels] = useState<Model[]>([]);
  const [activeModel, setActiveModel] = useState<Model | null>(null);
  const [backendStatus, setBackendStatus] = useState<any>(null);
  const [microphone, setMicrophone] = useState("Idle");
  const [engineEnabled, setEngineEnabled] = useState(true);
  const [muted, setMuted] = useState(false);
  const [room, setRoom] = useState("");
  const [peerId, setPeerId] = useState("");
  const [remoteId, setRemoteId] = useState("");
  const [incoming, setIncoming] = useState<any>(null);
  const [connected, setConnected] = useState(false);
  const [callSeconds, setCallSeconds] = useState(0);
  const [metrics, setMetrics] = useState({ capture: 0, inference: 0, output: 0, network: 0 });
  const [levels, setLevels] = useState<number[]>(Array(28).fill(3));
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);

  const api = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";
  const signalingUrl = process.env.NEXT_PUBLIC_SIGNALING_URL || "ws://127.0.0.1:3001";
  const mediaRef = useRef<MediaStream | null>(null);
  const contextRef = useRef<AudioContext | null>(null);
  const destinationRef = useRef<MediaStreamAudioDestinationNode | null>(null);
  const playbackRef = useRef<AudioWorkletNode | null>(null);
  const conversionSocketRef = useRef<WebSocket | null>(null);
  const signalSocketRef = useRef<WebSocket | null>(null);
  const peerRef = useRef<RTCPeerConnection | null>(null);
  const senderRef = useRef<RTCRtpSender | null>(null);
  const originalPreviewRef = useRef<MediaStreamAudioSourceNode | null>(null);

  async function refresh() {
    try {
      const [statusRes, modelRes] = await Promise.all([fetch(`${api}/api/status`), fetch(`${api}/api/models`)]);
      setBackendStatus(await statusRes.json());
      const data = await modelRes.json();
      setModels(data.models || []);
      setActiveModel(data.active || null);
    } catch {
      setBackendStatus({ ready: false, error: "Backend unavailable" });
    }
  }

  useEffect(() => { refresh(); }, []);
  useEffect(() => {
    navigator.mediaDevices?.enumerateDevices().then((list) => setDevices(list.filter((d) => d.kind === "audioinput")));
  }, []);
  useEffect(() => {
    if (!connected) return;
    const timer = window.setInterval(() => setCallSeconds((v) => v + 1), 1000);
    return () => clearInterval(timer);
  }, [connected]);

  async function selectModel(id: string) {
    const res = await fetch(`${api}/api/models/load`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ model_id: id }) });
    if (res.ok) {
      const data = await res.json();
      setActiveModel(data.model);
    }
  }

  async function startStudio(deviceId?: string) {
    if (mediaRef.current) return;
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { deviceId: deviceId ? { exact: deviceId } : undefined, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      mediaRef.current = stream;
      setMicrophone("Permission granted");

      const context = new AudioContext({ latencyHint: "interactive" });
      await context.resume();
      contextRef.current = context;
      await context.audioWorklet.addModule("/capture.worklet.js");
      await context.audioWorklet.addModule("/playback.worklet.js");

      const source = context.createMediaStreamSource(stream);
      const capture = new AudioWorkletNode(context, "capture-processor");
      source.connect(capture);

      const playback = new AudioWorkletNode(context, "playback-processor");
      playbackRef.current = playback;
      const destination = context.createMediaStreamDestination();
      destinationRef.current = destination;
      playback.connect(destination);
      playback.connect(context.destination);

      const analyser = context.createAnalyser();
      analyser.fftSize = 256;
      source.connect(analyser);
      const analyserData = new Uint8Array(analyser.frequencyBinCount);
      const animate = () => {
        analyser.getByteFrequencyData(analyserData);
        setLevels(Array.from(analyserData.slice(0, 28), (v) => Math.max(3, v / 3)));
        if (mediaRef.current) requestAnimationFrame(animate);
      };
      animate();

      const socket = new WebSocket(`${api.replace(/^http/, "ws")}/ws/convert`);
      conversionSocketRef.current = socket;
      socket.binaryType = "arraybuffer";
      socket.onopen = () => {
        socket.send(JSON.stringify({ type: "settings", enabled: engineEnabled, pitch_shift: 12 }));
        capture.port.onmessage = (event) => socket.send(event.data);
      };
      socket.onmessage = (event) => {
        if (typeof event.data === "string") {
          const message = JSON.parse(event.data);
          if (message.type === "metrics") setMetrics((old) => ({ ...old, capture: message.capture_ms || 0, inference: message.total_ms || old.inference, output: message.output_ms || old.output }));
        } else {
          playback.port.postMessage(event.data, [event.data]);
        }
      };
    } catch (error: any) {
      setMicrophone(error.message || "Microphone unavailable");
    }
  }

  function stopStudio() {
    conversionSocketRef.current?.close();
    mediaRef.current?.getTracks().forEach((track) => track.stop());
    mediaRef.current = null;
    contextRef.current?.close();
    contextRef.current = null;
    setMicrophone("Stopped");
  }

  function previewOriginal(enabled: boolean) {
    if (!contextRef.current || !mediaRef.current) return;
    if (!enabled) {
      originalPreviewRef.current?.disconnect();
      originalPreviewRef.current = null;
      return;
    }
    const source = contextRef.current.createMediaStreamSource(mediaRef.current);
    source.connect(contextRef.current.destination);
    originalPreviewRef.current = source;
  }

  function connectSignaling() {
    const id = peerId || `guest-${Math.random().toString(36).slice(2, 8)}`;
    setPeerId(id);
    const socket = new WebSocket(signalingUrl);
    signalSocketRef.current = socket;
    socket.onopen = () => socket.send(JSON.stringify({ type: "register", peerId: id }));
    socket.onmessage = async (event) => {
      const message = JSON.parse(event.data);
      if (message.type === "incoming-call") setIncoming(message);
      if (message.type === "signal") await handleSignal(message);
      if (message.type === "call-ended") endCall(false);
    };
  }

  function makePeer() {
    const pc = new RTCPeerConnection({
      iceServers: [{ urls: ["stun:stun.l.google.com:19302"] }, ...(process.env.NEXT_PUBLIC_TURN_URL ? [{ urls: process.env.NEXT_PUBLIC_TURN_URL, username: process.env.NEXT_PUBLIC_TURN_USERNAME, credential: process.env.NEXT_PUBLIC_TURN_CREDENTIAL }] : [])],
    });
    pc.onicecandidate = (event) => {
      if (event.candidate && remoteId) signal({ type: "signal", signalType: "ice", data: event.candidate.toJSON(), to: remoteId });
    };
    pc.onconnectionstatechange = () => setConnected(["connected", "completed"].includes(pc.connectionState));
    pc.ontrack = (event) => {
      const audio = new Audio();
      audio.srcObject = event.streams[0];
      audio.autoplay = true;
    };
    peerRef.current = pc;
    return pc;
  }

  function signal(payload: any) {
    signalSocketRef.current?.send(JSON.stringify({ ...payload, from: peerId, to: payload.to }));
  }

  async function createCall() {
    if (!destinationRef.current) await startStudio();
    if (!signalSocketRef.current || signalSocketRef.current.readyState !== WebSocket.OPEN) connectSignaling();
    const target = room.trim();
    if (!target) return;
    setRemoteId(target);
    const pc = makePeer();
    destinationRef.current?.stream.getAudioTracks().forEach((track) => {
      senderRef.current = pc.addTrack(track, destinationRef.current!.stream);
    });
    const offer = await pc.createOffer();
    await pc.setLocalDescription(offer);
    signal({ type: "incoming-call", to: target, from: peerId, room });
    signal({ type: "signal", signalType: "offer", data: offer, to: target });
  }

  async function handleSignal(message: any) {
    const pc = peerRef.current || makePeer();
    if (message.signalType === "offer") {
      setRemoteId(message.from);
      await pc.setRemoteDescription(message.data);
      if (!senderRef.current && destinationRef.current) {
        destinationRef.current.stream.getAudioTracks().forEach((track) => {
          senderRef.current = pc.addTrack(track, destinationRef.current!.stream);
        });
      }
      const answer = await pc.createAnswer();
      await pc.setLocalDescription(answer);
      signal({ type: "signal", signalType: "answer", data: answer, to: message.from });
      setConnected(true);
    }
    if (message.signalType === "answer") {
      await pc.setRemoteDescription(message.data);
    }
    if (message.signalType === "ice" && pc.remoteDescription) {
      await pc.addIceCandidate(message.data);
    }
  }

  async function acceptCall() {
    if (!incoming) return;
    if (!destinationRef.current) await startStudio();
    setRoom(incoming.room || incoming.from);
    setRemoteId(incoming.from);
    setIncoming(null);
  }

  function toggleMute() {
    const next = !muted;
    setMuted(next);
    destinationRef.current?.stream.getAudioTracks().forEach((track) => {
      track.enabled = !next;
    });
  }

  function endCall(notify = true) {
    if (notify && remoteId) signal({ type: "call-ended", to: remoteId });
    peerRef.current?.close();
    peerRef.current = null;
    senderRef.current = null;
    setConnected(false);
    setCallSeconds(0);
  }

  async function uploadModel(file: File) {
    const form = new FormData();
    form.append("file", file);
    form.append("name", file.name.replace(/\.onnx$/i, ""));
    const res = await fetch(`${api}/api/models/upload`, { method: "POST", body: form });
    if (res.ok) refresh();
  }

  return (
    <main className="shell">
      <aside className="sidebar">
        <div className="brand">Voice<span>Morph</span> AI</div>
        <nav className="nav">
          {["Dashboard", "Voice Studio", "Calling", "Settings"].map((item) => (
            <button key={item} className={tab === item ? "active" : ""} onClick={() => setTab(item)}>{item}</button>
          ))}
        </nav>
      </aside>
      <section className="main">
        {tab === "Dashboard" && (
          <>
            <h1>Live Voice Dashboard</h1>
            <div className="grid">
              <div className="card">
                <h2>Voice Studio</h2>
                <div className="status-row">
                  <div className={`pill ${backendStatus?.ready ? "ok" : ""}`}>AI engine: {backendStatus?.ready ? "Ready" : backendStatus?.error || "Checking"}</div>
                  <div className="pill">Microphone: {microphone}</div>
                  <div className="pill">Model: {activeModel?.name || "None"}</div>
                </div>
                <div className="meter" style={{ marginTop: 18 }}>{levels.map((v, i) => <div className="bar" key={i} style={{ height: v }} />)}</div>
                <div className="controls">
                  <button className="primary" onClick={() => startStudio()} disabled={!!mediaRef.current}>Enable Microphone</button>
                  <button className="secondary" onClick={() => stopStudio()}>Stop</button>
                </div>
              </div>
              <div className="card">
                <h3>Performance</h3>
                <div className="metrics">
                  <div className="metric">Capture<b>{metrics.capture.toFixed(1)} ms</b></div>
                  <div className="metric">Inference<b>{metrics.inference.toFixed(1)} ms</b></div>
                  <div className="metric">Output<b>{metrics.output.toFixed(1)} ms</b></div>
                </div>
              </div>
              <div className="card" style={{ gridColumn: "1 / -1" }}>
                <h2>Select Female Voice</h2>
                <div className="model-grid">
                  {models.map((model) => (
                    <button key={model.id} className={`model ${activeModel?.id === model.id ? "selected" : ""}`} onClick={() => selectModel(model.id)}>
                      <strong>{model.name}</strong><small>{model.description || model.filename}</small>
                    </button>
                  ))}
                  {models.length === 0 && <div className="pill">No compatible models detected</div>}
                </div>
              </div>
            </div>
          </>
        )}
        {tab === "Voice Studio" && (
          <div className="grid">
            <div className="card"><h2>Live Conversion</h2><div className="status-row"><div className="pill ok">Continuous mode</div><div className="pill">{activeModel?.name || "Loading model"}</div></div><div className="meter" style={{ marginTop: 18 }}>{levels.map((v, i) => <div className="bar" key={i} style={{ height: v }} />)}</div><div className="controls"><button className="primary" onClick={() => startStudio()}>Start Conversion</button><button className="secondary" onClick={() => previewOriginal(true)}>Preview Original Locally</button><button className="secondary" onClick={() => previewOriginal(false)}>Hide Original</button></div></div>
            <div className="card"><h3>Conversion Settings</h3><label><input type="checkbox" checked={engineEnabled} onChange={(e) => { setEngineEnabled(e.target.checked); conversionSocketRef.current?.send(JSON.stringify({ type: "settings", enabled: e.target.checked })); }} /> Enable conversion</label><p>Only converted audio is sent to WebRTC recipients.</p></div>
          </div>
        )}
        {tab === "Calling" && (
          <div className="grid">
            <div className="card">
              <h2>Web Calling</h2>
              {incoming && <div className="card incoming"><strong>Incoming call from {incoming.from}</strong><div className="controls"><button className="primary" onClick={acceptCall}>Accept</button><button className="danger" onClick={() => setIncoming(null)}>Reject</button></div></div>}
              <div className="status-row" style={{ margin: "16px 0" }}><div className={`pill ${connected ? "ok" : ""}`}>{connected ? "Connected" : "Not connected"}</div><div className="pill">{connected ? `Call ${callSeconds}s` : "Ready"}</div></div>
              <div className="call-row"><input placeholder="Recipient peer ID" value={room} onChange={(e) => setRoom(e.target.value)} /><button className="secondary" onClick={connectSignaling}>Register</button></div>
              <div className="controls"><button className="primary" onClick={createCall}>Create / Join Call</button><button className="secondary" onClick={toggleMute}>{muted ? "Unmute" : "Mute"}</button><button className="danger" onClick={() => endCall()}>End Call</button></div>
              <p>Your ID: <b>{peerId || "Not registered"}</b></p>
            </div>
            <div className="card"><h3>Privacy</h3><p>The original microphone track is never added to the RTCPeerConnection. The browser sends only the MediaStreamDestination containing converted output.</p></div>
          </div>
        )}
        {tab === "Settings" && (
          <div className="grid">
            <div className="card"><h2>Audio Devices</h2><select onChange={(e) => startStudio(e.target.value)}><option value="">Default microphone</option>{devices.map((d) => <option value={d.deviceId} key={d.deviceId}>{d.label || d.deviceId}</option>)}</select><p>Microphone 16 kHz capture, model output 40/48 kHz.</p></div>
            <div className="card"><h2>Import RVC v2 Model</h2><input type="file" accept=".onnx" onChange={(e) => e.target.files?.[0] && uploadModel(e.target.files[0])} /><p>Only 768-feature RVC v2 ONNX models are accepted.</p></div>
          </div>
        )}
      </section>
    </main>
  );
}
