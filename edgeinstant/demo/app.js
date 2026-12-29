import {label, translate} from "./i18n.js";

const el = (id) => document.getElementById(id);
const {protocol, host} = location;
let socket, ctx, micStream, micNode, cameraStream, attachment, activeTurn = null, player, sessionInfo;
let lastSpeech = null, sentText = null, cameraTimer;
const entries = new Map();

function status(key, value) { label(el("status"), key, value); }
function open() { return socket?.readyState === WebSocket.OPEN; }
function send(value) { if (open()) socket.send(JSON.stringify(value)); }

function addEntry(role) {
  el("conversation").querySelector(".empty")?.remove();
  const article = document.createElement("article");
  article.className = "entry " + role;
  const caption = document.createElement("small");
  label(caption, role);
  const content = document.createElement("div");
  article.append(caption, content);
  el("conversation").append(article);
  article.scrollIntoView({block: "nearest"});
  return {caption, content};
}

const ECHO_TAIL = .5;  // seconds the room and the audio path keep carrying a sound after it was played

class Playback {
  constructor() {
    this.chunks = [];
    this.end = 0;
    this.turn = null;
    this.item = null;
    this.stopped = null;  // turn whose late chunks must not play
    this.backchannel = null;
    this.quiet = 0;
  }
  clock() {
    const output = ctx.getOutputTimestamp?.();
    return output?.performanceTime > 0 ? output.contextTime :
      Math.max(0, ctx.currentTime - (ctx.baseLatency || .01) - (ctx.outputLatency || 0));
  }
  sound(event) {
    const raw = Uint8Array.from(atob(event.delta ?? event.audio), byte => byte.charCodeAt(0));
    const data = new DataView(raw.buffer);
    const buffer = ctx.createBuffer(1, raw.length / 2, event.rate);
    const floats = buffer.getChannelData(0);
    for (let i = 0; i < floats.length; i++) floats[i] = data.getInt16(2 * i, true) / 32768;
    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);
    return {source, duration: buffer.duration};
  }
  add(event) {
    if (event.turn === this.stopped) return;
    if (event.turn !== this.turn) {
      this.turn = event.turn;
      this.item = event.item_id;
      this.end = 0;
      this.chunks = [];
    }
    const sound = this.sound(event);
    const now = ctx.currentTime;
    const at = this.end === 0 ? now + .035 : Math.max(this.end, now);
    if (this.end === 0) this.caption(at - now);
    this.end = at + sound.duration;
    sound.source.start(at);
    this.chunks.push({...sound, at, until: this.end, event});
  }
  caption(delay) {
    const origin = sentText ?? lastSpeech;
    const entry = entries.get(this.turn);
    if (origin === null || !entry) return;
    const audible = performance.now() + (delay + (ctx.outputLatency || 0)) * 1000;
    label(entry.caption, "firstAudio", Math.round(Math.max(0, audible - origin)));
  }
  affirm(event) {
    if (this.playing() || activeTurn !== null) return;
    const sound = this.sound(event);
    const at = ctx.currentTime + .025;
    sound.source.start(at);
    this.backchannel = {...sound, at, until: at + sound.duration};
  }
  playing() {
    const now = this.clock();
    return this.chunks.some(c => c.at <= now && now < c.until) ||
      (this.backchannel && this.backchannel.at <= now && now < this.backchannel.until) || false;
  }
  echoing() {
    const now = this.clock();
    return now < this.quiet ||
      [...this.chunks, this.backchannel].some(sound => sound && sound.at <= now && now < sound.until + ECHO_TAIL);
  }
  played(now) {
    let offset = 0;
    for (const {at, event, until} of this.chunks) {
      if (now < at) break;
      offset = now >= until ? event.sample_end : event.sample_start + Math.floor((now - at) * event.rate);
    }
    return offset;
  }
  stop(event) {
    // The server stopped this reply: silence everything scheduled from now on and say how much was heard.
    if (this.turn !== event.turn) return;
    this.stopped = event.turn;
    const cutoff = ctx.currentTime;
    this.quiet = cutoff + ECHO_TAIL;
    for (const item of this.chunks) {
      if (item.until > cutoff) item.source.stop(cutoff);
    }
    send({type: "conversation.item.truncate", item_id: this.item, content_index: 0,
          audio_end_ms: Math.floor(this.played(cutoff) * 1000 / this.chunks[0].event.rate)});
    this.chunks = [];
    this.turn = null;
  }
  close() {
    for (const {source} of this.chunks) source.stop();
    this.backchannel?.source.stop();
    this.chunks = [];
  }
}

const clockTool = {
  type: "function",
  function: {
    name: "get_local_time", get description() { return translate("clockDescription"); },
    parameters: {type: "object", properties: {}, additionalProperties: false}
  }
};

function sendMessage(text, image) {
  const content = text ? [{type: "input_text", text}] : [];
  if (image) content.push({type: "input_image", image_url: image});
  send({type: "conversation.item.create", item: {type: "message", role: "user", content}});
}

function receive(event) {
  const data = JSON.parse(event.data);
  if (data.type === "session.created") {
    sessionInfo = data.session.edgeinstant;
    if (el("clock").checked) {
      send({type: "session.update", session: {tools: [clockTool]}});
      return;
    }
  }
  if (data.type === "session.created" || data.type === "session.updated") {
    status(el("clock").checked ? "tryClock" : "connected", sessionInfo.channels);
    for (const id of ["mic", "speaker", "camera", "text", "image", "send"]) el(id).disabled = false;
  } else if (data.type === "response.function_call_arguments.done") {
    if (data.name !== clockTool.function.name || !el("clock").checked) return;
    const output = new Date().toLocaleString(document.documentElement.lang);
    const entry = entries.get(data.turn);
    if (entry && !entry.content.textContent) {
      entry.content.parentElement.remove();
      entries.delete(data.turn);
    }
    addEntry("tool").content.textContent = data.name + "(" + data.arguments + ") → " + output;
    send({type: "conversation.item.create", item: {type: "function_call_output", call_id: data.call_id, output}});
  } else if (data.type === "edgeinstant.function_call_output.timeout") {
    status("timeout");
  } else if (data.type === "edgeinstant.function_call_output.discarded") {
    status("expired");
  } else if (data.type === "response.created") {
    activeTurn = data.turn;
    el("stop").disabled = false;
    const entry = addEntry("assistant");
    entries.set(data.turn, entry);
  } else if (data.type === "response.output_audio_transcript.delta") {
    const entry = entries.get(data.turn);
    if (entry) entry.content.textContent = data.text;
  } else if (data.type === "response.output_audio.delta") {
    player.add(data);
  } else if (data.type === "edgeinstant.backchannel") {
    player.affirm(data);
  } else if (data.type === "edgeinstant.playback.stop_requested") {
    player.stop(data);
  } else if (data.type === "response.output_audio_transcript.done") {
    const entry = entries.get(data.turn);
    if (entry && data.transcript) entry.content.textContent = data.transcript;
    else if (entry) label(entry.content, "interrupted");
    entries.delete(data.turn);
    activeTurn = sentText = null;
    el("stop").disabled = true;
  } else if (data.type === "conversation.item.created" && data.item.type === "message" &&
             data.item.content.every(part => part.type === "input_image")) {
    status("accepted");
  } else if (data.type === "edgeinstant.function_calls.cancelled") {
    status("cancelled");
  } else if (data.type === "edgeinstant.history.compacted") {
    status("context");
  } else if (data.type === "error") {
    status("error", data.error.message);
  }
}

function micOff() {
  micStream?.getTracks().forEach(track => track.stop());
  micNode?.disconnect();
  micStream = micNode = null;
  label(el("mic"), "micOn");
  el("speaker").hidden = false;
}

function cameraOff() {
  if (cameraStream) send({type: "edgeinstant.camera.stop"});
  clearTimeout(cameraTimer);
  cameraStream?.getTracks().forEach(track => track.stop());
  cameraStream = null;
  el("cameraView").srcObject = null;
  el("cameraView").hidden = el("snapshot").hidden = true;
  label(el("camera"), "cameraOn");
}

el("connect").onclick = async () => {
  if (open()) { socket.close(); return; }
  el("clock").disabled = el("connect").disabled = true;
  let ready = false;
  try {
    ctx = new AudioContext({latencyHint: "interactive"});
    await ctx.resume();
    player = new Playback();
    socket = new WebSocket((protocol === "https:" ? "wss://" : "ws://") + host + "/v1/realtime");
    socket.onmessage = receive;
    socket.onopen = () => {
      ready = true;
      label(el("connect"), "disconnect");
      el("connect").disabled = false;
    };
    socket.onclose = () => {
      status(ready ? "closed" : "failed");
      micOff();
      cameraOff();
      player.close();
      void ctx.close();
      entries.clear();
      activeTurn = sentText = lastSpeech = sessionInfo = null;
      for (const id of ["mic", "speaker", "camera", "text", "image", "send", "stop"]) el(id).disabled = true;
      el("clock").disabled = false;
      label(el("connect"), "connect");
      el("connect").disabled = false;
    };
    status("connecting");
  } catch (error) {
    player?.close();
    if (ctx?.state !== "closed") void ctx?.close();
    el("clock").disabled = el("connect").disabled = false;
    status("error", error.message);
  }
};

async function micOn(speakers) {
  // Through speakers the microphone would hear the reply and answer it, so it is silent while a reply plays.
  try {
    await ctx.audioWorklet.addModule("/mic.js");
    micStream = await navigator.mediaDevices.getUserMedia({
      audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: false}
    });
    const {frame_samples: frameSamples, input_rate: inputRate, limits} = sessionInfo;
    const uploadBytes = inputRate * Int16Array.BYTES_PER_ELEMENT * limits.upload_buffer_ms / 1000;
    micNode = new AudioWorkletNode(ctx, "edgeinstant-mic", {
      numberOfOutputs: 0, processorOptions: {frameSamples, inputRate}
    });
    ctx.createMediaStreamSource(micStream).connect(micNode);
    micNode.port.onmessage = ({data}) => {
      if (!open() || !micStream) return;
      if (socket.bufferedAmount > uploadBytes) {
        status("upload");
        socket.close(1000);
        return;
      }
      if (speakers && player.echoing()) {
        socket.send(new ArrayBuffer(data.pcm.byteLength));
        return;
      }
      if (data.rms > limits.speech_rms) lastSpeech = performance.now();
      socket.send(data.pcm);
    };
    label(el("mic"), "micOff");
    el("speaker").hidden = true;
  } catch (error) {
    micOff();
    status("micError", error.message);
  }
}

el("mic").onclick = () => micStream ? micOff() : micOn(false);
el("speaker").onclick = () => micOn(true);

function attach(file) {
  if (!sessionInfo) return;
  const {image_types: imageTypes, limits} = sessionInfo;
  if (!file || !imageTypes.includes(file.type) || file.size > limits.image_bytes) {
    status("wrongImage");
    return;
  }
  clearImage();
  attachment = file;
  el("preview").src = URL.createObjectURL(file);
  for (const id of ["preview", "remove", "sendImage"]) el(id).hidden = false;
}

function clearImage() {
  if (el("preview").src.startsWith("blob:")) URL.revokeObjectURL(el("preview").src);
  el("preview").removeAttribute("src");
  for (const id of ["preview", "remove", "sendImage"]) el(id).hidden = true;
  el("image").value = "";
  attachment = null;
}

function encodedImage(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

el("camera").onclick = async () => {
  if (cameraStream) { cameraOff(); return; }
  try {
    cameraStream = await navigator.mediaDevices.getUserMedia({video: true, audio: false});
    el("cameraView").srcObject = cameraStream;
    el("cameraView").hidden = el("snapshot").hidden = false;
    label(el("camera"), "cameraOff");
    if (sessionInfo.camera) {
      const {fps, max_pixels: maxPixels} = sessionInfo.camera;
      const canvas = document.createElement("canvas");
      const sendFrame = () => {
        if (!open() || !cameraStream) return;
        if (socket.bufferedAmount <= sessionInfo.limits.image_bytes && capture(canvas, maxPixels)) {
          send({type: "edgeinstant.camera.frame", image: canvas.toDataURL("image/jpeg", .85)});
        }
        cameraTimer = setTimeout(sendFrame, 1000 / fps);
      };
      cameraTimer = setTimeout(sendFrame, 1000 / fps);
    }
  } catch (error) { status("cameraError", error.message); }
};

function capture(canvas, maxPixels, maxSide = Infinity) {
  const video = el("cameraView");
  const {videoWidth: width, videoHeight: height} = video;
  if (!width || !height) return false;
  const scale = Math.min(1, Math.sqrt(maxPixels / (width * height)), maxSide / Math.max(width, height));
  canvas.width = Math.max(1, Math.floor(width * scale));
  canvas.height = Math.max(1, Math.floor(height * scale));
  canvas.getContext("2d").drawImage(video, 0, 0, canvas.width, canvas.height);
  return true;
}

el("snapshot").onclick = () => {
  const canvas = document.createElement("canvas");
  if (capture(canvas, Infinity, 900)) canvas.toBlob(attach, "image/jpeg", .88);
};
el("image").onchange = (event) => attach(event.target.files[0]);
el("remove").onclick = clearImage;
document.ondragover = (event) => {
  if (!open()) return;
  event.preventDefault();
  document.body.classList.add("drag");
};
document.ondragleave = () => document.body.classList.remove("drag");
document.ondrop = (event) => {
  if (!open()) return;
  event.preventDefault();
  document.body.classList.remove("drag");
  attach(event.dataTransfer.files[0]);
};
el("sendImage").onclick = async () => {
  if (!attachment || !open()) return;
  sendMessage("", await encodedImage(attachment));
  clearImage();
};
el("form").onsubmit = async (event) => {
  event.preventDefault();
  const text = el("text").value.trim();
  if (!open() || !(text || attachment)) return;
  if (activeTurn !== null) { status("wait"); return; }
  const image = attachment ? await encodedImage(attachment) : undefined;
  sendMessage(text, image);
  send({type: "response.create"});
  sentText = performance.now();
  const {content} = addEntry("user");
  if (text) content.textContent = text;
  else label(content, "sent");
  el("text").value = "";
  clearImage();
};
el("stop").onclick = () => send({type: "response.cancel"});
