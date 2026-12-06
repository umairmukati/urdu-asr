// Runs the speech recogniser off the page's main thread: downloads a model once (kept in the
// browser's cache), loads it into the WebAssembly build of transcribe.cpp, transcribes PCM.
importScripts("transcribe.js");

let M = null, loaded = null;
const CACHE = "urdu-asr-models-v1";

async function fetchModel(url) {
  const cache = await caches.open(CACHE);
  let resp = await cache.match(url);
  if (!resp) {
    const net = await fetch(url);
    if (!net.ok) throw new Error(`download failed (${net.status}) for ${url}`);
    const total = Number(net.headers.get("content-length")) || 0;
    const reader = net.body.getReader();
    const parts = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      got += value.length;
      postMessage({ type: "progress", got, total });
    }
    const blob = new Blob(parts);
    try { await cache.put(url, new Response(blob)); } catch (e) { /* storage full: use it once */ }
    return new Uint8Array(await blob.arrayBuffer());
  }
  return new Uint8Array(await resp.arrayBuffer());
}

onmessage = async (e) => {
  const msg = e.data;
  try {
    if (!M) M = await createTranscribe({ print: () => {}, printErr: () => {} });
    if (msg.type === "load") {
      if (loaded === msg.url) { postMessage({ type: "loaded" }); return; }
      const bytes = await fetchModel(msg.url);
      postMessage({ type: "status", text: "Loading the model…" });
      loaded = null;                     // tc_load frees the previous model first
      try { M.FS.unlink("/m.gguf"); } catch (err) { /* first model */ }
      M.FS.writeFile("/m.gguf", bytes);
      const st = M.ccall("tc_load", "number", ["string"], ["/m.gguf"]);
      if (st !== 0) throw new Error("the engine could not load this model (status " + st + ")");
      M.FS.unlink("/m.gguf");
      loaded = msg.url;
      postMessage({ type: "loaded" });
    } else if (msg.type === "run") {
      const pcm = msg.pcm;
      const ptr = M._malloc(pcm.length * 4);
      M.HEAPF32.set(pcm, ptr / 4);
      const t0 = performance.now();
      const text = M.ccall("tc_run", "string", ["number", "number", "string"], [ptr, pcm.length, "ur"]);
      M._free(ptr);
      postMessage({ type: "result", text, seconds: pcm.length / 16000, took: (performance.now() - t0) / 1000 });
    }
  } catch (err) {
    postMessage({ type: "error", text: String(err && err.message || err) });
  }
};
