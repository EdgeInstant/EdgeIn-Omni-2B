const messages = {
  title: ["EdgeInstant voice demo", "EdgeInstant 语音演示"],
  language: ["Language", "语言"],
  devices: ["Connection and devices", "连接与设备"],
  captions: ["Conversation", "对话字幕"],
  offline: ["Not connected", "尚未连接"],
  connect: ["Connect", "连接"],
  disconnect: ["Disconnect", "断开"],
  connecting: ["Connecting…", "正在连接"],
  connected: ["Connected · Channels: {}", "已连接 · {} 路"],
  tryClock: ["Connected · Try asking “What time is it?”", "已连接 · 可以问「现在几点了？」"],
  closed: ["Disconnected", "已断开"],
  failed: ["Could not connect to the voice session", "无法连接到实时会话"],
  clock: ["Local time tool", "本地时间工具"],
  clockDescription: ["Get the date and time on the user's device.", "查询用户设备的当前日期和本地时间。"],
  tool: ["Local tool", "本地工具"],
  expired: ["Tool result expired", "工具结果已失效"],
  cancelled: ["Tool calls cancelled", "工具调用已取消"],
  timeout: ["Timed out waiting for the tool", "等待工具结果超时"],
  micOn: ["Microphone · headphones", "开麦克风 · 戴耳机"],
  speakerOn: ["Microphone · speakers", "开麦克风 · 外放"],
  micOff: ["Mute microphone", "关闭麦克风"],
  micError: ["Microphone · {}", "麦克风 · {}"],
  upload: ["Disconnected because microphone uploads fell behind", "上传积压，已断开以保留麦克风时间轴"],
  cameraOn: ["Start camera", "打开相机"],
  cameraOff: ["Stop camera", "关闭相机"],
  cameraError: ["Camera · {}", "相机 · {}"],
  snapshot: ["Take photo", "拍摄"],
  empty: ["Connect to speak, send a message or drop an image here.", "接通后可以直接开口，也可以发送文字或拖入图片。"],
  attach: ["Choose image", "选择图片"],
  preview: ["Image to send", "待发送的图片"],
  sendImage: ["Send image", "发送图片"],
  remove: ["Remove image", "移除图片"],
  wrongImage: ["Choose a PNG, JPEG or WebP image within the size limit", "请选择符合大小限制的 PNG、JPEG 或 WebP 图片"],
  sent: ["Image sent", "已发送图片"],
  accepted: ["Image added. Speak or type to continue.", "图片已加入会话，开口或输入文字继续"],
  type: ["Type a message", "输入文字"],
  send: ["Send", "发送"],
  stop: ["Interrupt", "打断回复"],
  wait: ["Interrupt or wait for the current reply to finish", "请先打断当前回复或等它播完"],
  context: ["Earlier messages reached the context limit", "早期对话已达到上下文上限"],
  user: ["You", "你"],
  assistant: ["EdgeInstant", "EdgeInstant"],
  firstAudio: ["EdgeInstant · First audio {} ms", "EdgeInstant · 首音 {} ms"],
  interrupted: ["(interrupted)", "（已打断）"],
  error: ["Error · {}", "错误 · {}"]
};

const selector = document.getElementById("language");
selector.value = /^zh\b/i.test(navigator.language) ? "zh-CN" : "en";

export function translate(key, value = "") {
  return messages[key][selector.value === "en" ? 0 : 1].replace("{}", () => value);
}

// Retain the message key, not the translated text, when a control changes state.
export function label(node, key, value = "") {
  node.dataset.label = key;
  node.dataset.value = value;
  const text = translate(key, value);
  if (node.matches("textarea")) node.placeholder = text;
  if (node.matches("img")) node.alt = text;
  else if (node.matches("section, select, textarea")) node.setAttribute("aria-label", text);
  else node.textContent = text;
}

function render() {
  document.documentElement.lang = selector.value;
  for (const node of document.querySelectorAll("[data-label]")) {
    label(node, node.dataset.label, node.dataset.value);
  }
}
selector.onchange = render;
render();
