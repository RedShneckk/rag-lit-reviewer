const state = {
  pdfs: [],
  chunks: [],
  vectorStore: [],
  tf: null,  
  embedder: null,
  isIndexing: false,
  webllm: null,
  engine: null,
  chatHistory: [],
  isModelLoading: false,
  isGenerating: false,

};

async function loadTransformers() {
  if (state.tf) return state.tf;

  setStatus("Loading Transformers.js...");
  state.tf = await import(
    "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/transformers.min.js"
  );

  const { env } = state.tf;
  env.allowRemoteModels = true;
  env.useBrowserCache = true;

  env.backends.onnx.wasm.wasmPaths =
    "https://cdn.jsdelivr.net/npm/@xenova/transformers@2.17.2/dist/";

  setStatus("Transformers.js ready.");
  return state.tf;
}

const $ = (id) => document.getElementById(id);

function setStatus(msg) {
  $("status").textContent = msg || "";
}

function logLine(msg) {
  $("log").textContent += msg + "\n";
  $("log").scrollTop = $("log").scrollHeight;
}

function refreshCounts() {
  $("pdfCount").textContent = String(state.pdfs.length);
  $("chunkCount").textContent = String(state.chunks.length);
}
function isJunkChunk(text) {
  const t = text.toLowerCase();
  const junkPatterns = [
    "taylor & francis",
    "informa",
    "registered in england",
    "subscription",
    "doi:",
    "copyright",
    "all rights reserved",
    "publisher"
  ];
  return junkPatterns.some((p) => t.includes(p));
}

function chunkText(text, chunkSize = 500, overlap = 100) {
  const cleaned = (text || "").replace(/\s+/g, " ").trim();
  const chunks = [];
  if (!cleaned) return chunks;

  let start = 0;
  while (start < cleaned.length) {
    const end = Math.min(start + chunkSize, cleaned.length);
    chunks.push(cleaned.slice(start, end));
    if (end === cleaned.length) break;
    start = end - overlap;
    if (start < 0) start = 0;
  }
  return chunks;
}

async function extractTextFromPdf(file) {

  if (!window.pdfjsLib || !window.pdfjsLib.getDocument) {
  throw new Error("pdf.js is not loaded Check the pdf.min.js script in index.html.");
}
  if (window.pdfjsLib?.GlobalWorkerOptions) {
   window.pdfjsLib.GlobalWorkerOptions.workerSrc = "./vendor/pdfjs/pdf.worker.min.js";



  }

  const arrayBuffer = await file.arrayBuffer();
  const loadingTask = window.pdfjsLib.getDocument({ data: arrayBuffer });
  const pdf = await loadingTask.promise;

  let fullText = "";
  for (let pageNum = 1; pageNum <= pdf.numPages; pageNum++) {
    const page = await pdf.getPage(pageNum);
    const content = await page.getTextContent();
    const pageText = content.items.map((it) => it.str).join(" ");
    fullText += pageText + "\n";
  }
  return fullText;
}

async function ingestPdfs(files) {
  const pdfFiles = Array.from(files || []).filter((f) => f.type === "application/pdf");
  if (pdfFiles.length === 0) {
    setStatus("no PDF detected.");
    return;
  }

  setStatus("Extracting...");
  logLine(`== Ingestion: ${pdfFiles.length} PDF(s) ==`);

  for (const file of pdfFiles) {
    try {
      logLine(`- Lecture: ${file.name} (${Math.round(file.size / 1024)} KB)`);
      const text = await extractTextFromPdf(file);
      state.pdfs.push({ name: file.name, size: file.size, text });

      const chunks = chunkText(text, 500, 100);
      const baseIndex = state.chunks.length;
      chunks.forEach((c, i) => {
        state.chunks.push({ source: file.name, chunkIndex: baseIndex + i, text: c });
      });

      logLine(`  text excerpt: ${text.trim().length} characters`);
      logLine(`  chunks: ${chunks.length}`);
      refreshCounts();
    } catch (err) {
      console.error(err);
      logLine(`  !! Error on ${file.name}: ${String(err?.message || err)}`);
    }
  }

  setStatus("Finished.");
  logLine("== End of ingestion ==");
}
function cosineSimilarity(a, b) {
  let dot = 0;
  let na = 0;
  let nb = 0;
  for (let i = 0; i < a.length; i++) {
    const x = a[i];
    const y = b[i];
    dot += x * y;
    na += x * x;
    nb += y * y;
  }
  const denom = Math.sqrt(na) * Math.sqrt(nb);
  return denom === 0 ? 0 : dot / denom;
}

async function getEmbedder() {
  if (state.embedder) return state.embedder;

  const { pipeline } = await loadTransformers();
  setStatus("Loading the embeddings model ");

  state.embedder = await pipeline("feature-extraction", "Xenova/all-MiniLM-L6-v2", {
    quantized: true
  });

  setStatus("Embeddings model ready.");
  return state.embedder;
}


async function embedText(text) {
  const embedder = await getEmbedder();
  const out = await embedder(text, { pooling: "mean", normalize: true });
  return out.data; 
}
function refreshEmbedCount() {
  const el = document.getElementById("embedCount");
  if (el) el.textContent = String(state.vectorStore.length);
}

async function buildVectorStore() {
  if (state.isIndexing) return;
  if (state.chunks.length === 0) {
    setStatus("No chunks to index.");
    return;
  }
  if (state.vectorStore.length === state.chunks.length) {
    setStatus("Embeddings already indexed.");
    return;
  }

  state.isIndexing = true;
  const indexBtn = document.getElementById("indexBtn");
  if (indexBtn) indexBtn.disabled = true;

  try {
    setStatus("Indexing embeddings...");
    logLine(`Indexing embeddings: ${state.chunks.length} chunks`);

    state.vectorStore = [];
    refreshEmbedCount();

    for (let i = 0; i < state.chunks.length; i++) {
      const c = state.chunks[i];
      const text = c.text.length > 2000 ? c.text.slice(0, 2000) : c.text;

      setStatus(`Indexing embeddings: ${i + 1}/${state.chunks.length}`);
      const emb = await embedText(text);

      state.vectorStore.push({
        source: c.source,
        chunkIndex: c.chunkIndex,
        text: c.text,
        embedding: emb
      });

      if ((i + 1) % 10 === 0) refreshEmbedCount();
    }

    refreshEmbedCount();
    setStatus("Indexing finished");
    logLine("End of indexation ");
  } finally {
    state.isIndexing = false;
    if (indexBtn) indexBtn.disabled = false;
  }
}

// top K

function renderSearchResults(results) {
  const box = document.getElementById("searchResults");
  if (!box) return;

  if (!results || results.length === 0) {
    box.innerHTML = `<div class="text-slate-400">Aucun résultat.</div>`;
    return;
  }

  box.innerHTML = results
    .map((r, idx) => {
      const snippet = r.text.replace(/\s+/g, " ").trim().slice(0, 220);
      return `
        <div class="rounded-lg border border-slate-800 bg-slate-900/40 p-2">
          <div class="text-slate-200 font-semibold">
            #${idx + 1} — score: ${r.score.toFixed(4)}
          </div>
          <div class="text-slate-400">
            source: ${r.source} — chunk #${r.chunkIndex}
          </div>
          <div class="text-slate-200 mt-1">${snippet}${r.text.length > 220 ? "…" : ""}</div>
        </div>
      `;
    })
    .join("");
}

async function searchTopChunks(query, topK = 5) {
  if (state.vectorStore.length === 0) {
    setStatus("Index embeddings first.");
    return [];
  }
  const qEmb = await embedText(query);

  const scored = state.vectorStore
  .filter((item) => !isJunkChunk(item.text))
  .map((item) => ({
    source: item.source,
    chunkIndex: item.chunkIndex,
    text: item.text,
    score: cosineSimilarity(qEmb, item.embedding)
  }));

  scored.sort((a, b) => b.score - a.score);
  return scored.slice(0, topK);
}

function clampInt(v, min, max, fallback) {
  const n = parseInt(v, 10);
  if (Number.isNaN(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function formatEvidence(results) {
  if (!results?.length) return "No evidence retrieved.";
  return results
    .map((r, i) => {
      const id = `C${i + 1}`;
      const header = `[${id}] source: ${r.source} — chunk #${r.chunkIndex} — score: ${r.score.toFixed(4)}`;
      const body = (r.text || "").trim();
      return `${header}\n${body}`;
    })
    .join("\n\n");
}

function buildQAPrompt(question, evidenceText) {
  return [
    "You are a careful assistant.",
    "Use only the evidence below to answer.",
    "If the answer is not supported by the evidence, say: \"I couldn't find it in the provided PDFs.\"",
    "Cite your claims with the evidence IDs, e.g. [C1], [C2].",
    "",
    "EVIDENCE:",
    evidenceText,
    "",
    "QUESTION:",
    question,
    "",
    "ANSWER (with citations):",
  ].join("\n");
}

function buildReviewPrompt(topic, evidenceText) {
  return [
    "You are a literature review assistant.",
    "Write in ENGLISH.",
    "Use ONLY the EVIDENCE below. Do not invent papers, authors, numbers, or claims.",
    "If evidence is missing for a point, explicitly say so.",
    "Every non-trivial claim must have citations like [C3] or [C1][C2].",
    "",
    "EVIDENCE:",
    evidenceText,
    "",
    "TASK:",
    `Write a concise literature review about: "${topic}"`,
    "",
    "REQUIRED STRUCTURE :",
    "1) Introduction",
    "2) Key themes (3-5 themes)",
    "3) Comparison & synthesis (agreements/disagreements across sources)",
    "4) Limitations & gaps (what is missing or unclear in these PDFs)",
    "5) Conclusion ",
    "",
    "OUTPUT RULES:",
    "- Keep it concise .",
    "- Add citations throughout.",
  ].join("\n");
}


function setModelStatus(text) {
  const el = document.getElementById("modelStatus");
  if (el) el.textContent = text;
}

function pushChat(role, content) {
  state.chatHistory.push({ role, content });
  renderChat();
}

const LIT_REVIEWER_SYSTEM_PROMPT = `
You are an Academic Researcher acting as a "Literature Reviewer".

Rules:
- Answer in English.
- Use ONLY the provided excerpts for factual claims.
- When you use an excerpt, cite it inline like [S1], [S2], etc.
- If the answer is not in the excerpts, say: "I cannot find this information in the provided documents."
- Be concise and structured when asked for a review (Intro / Themes / Limitations / Conclusion).
`.trim();
function escapeHtml(s) {
  return (s || "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

function renderCitations(sources) {
  const box = document.getElementById("citationsBox");
  if (!box) return;

  if (!sources || sources.length === 0) {
    box.innerHTML = `<div class="text-slate-500"> No sources found </div>`;
    return;
  }

  box.innerHTML = sources.map((s, i) => {
    const id = `S${i + 1}`;
    const snippet = (s.text || "").replace(/\s+/g, " ").trim().slice(0, 260);
    return `
      <div class="rounded-lg border border-slate-800 bg-slate-900/40 p-2">
        <div class="text-slate-200 font-semibold">[${id}] ${escapeHtml(s.source)} — chunk #${s.chunkIndex} — score ${s.score.toFixed(3)}</div>
        <div class="text-slate-200 mt-1">${escapeHtml(snippet)}${s.text.length > 260 ? "…" : ""}</div>
      </div>
    `;
  }).join("");
}
function buildUserMessageWithContext(question, sources) {
  const ctx = (sources || []).map((s, i) => {
    const id = `S${i + 1}`;
    return `[${id}] (source: ${s.source}, chunk: ${s.chunkIndex})\n${s.text}`;
  }).join("\n\n");

  return `
QUESTION:
${question}

EXCERPTS (must cite them):
${ctx || "(no excerpts available)"}

INSTRUCTIONS:
- Answer in English.
- Use ONLY the excerpts above for factual claims.
- Cite excerpts inline like [S1], [S2], etc.
- If the information is not in the excerpts, say so clearly.
`.trim();
}


function renderChat() {
  const box = document.getElementById("chatBox");
  if (!box) return;

  box.innerHTML = "";
  for (const m of state.chatHistory) {
    const row = document.createElement("div");
    row.className =
      "rounded-lg border border-slate-800 bg-slate-900/40 p-2";

    const who = document.createElement("div");
    who.className = "text-xs text-slate-400";
    who.textContent = m.role;

    const txt = document.createElement("div");
    txt.className = "text-slate-100 whitespace-pre-wrap";
    txt.textContent = m.content;

    row.appendChild(who);
    row.appendChild(txt);
    box.appendChild(row);
  }
  box.scrollTop = box.scrollHeight;
}

function resetChat() {
  state.chatHistory = [
    { role: "system", content: LIT_REVIEWER_SYSTEM_PROMPT }
  ];
  renderChat();
}

async function loadWebLLMModule() {
  if (state.webllm) return state.webllm;

  // Import WebLLM jsDelivr
  const url = "https://cdn.jsdelivr.net/npm/@mlc-ai/web-llm@0.2.80/+esm";
  state.webllm = await import(url);
  return state.webllm;
}

async function populateModelSelect() {
  const select = document.getElementById("modelSelect");
  if (!select) return;

  try {
    const webllm = await loadWebLLMModule();

    const list = webllm.prebuiltAppConfig?.model_list || [];
    select.innerHTML = "";

    if (list.length === 0) {
      select.innerHTML = `<option value="">No model found</option>`;
      return;
    }

    for (const m of list) {
      const opt = document.createElement("option");
      opt.value = m.model_id;
      opt.textContent = m.model_id;
      select.appendChild(opt);
    }

    
    select.value = list[0].model_id;
  } catch (err) {
    console.error(err);
    select.innerHTML = `<option value=""> Error loading templates </option>`;
  }
}

async function loadModel(modelId) {
  if (!modelId) {
    setModelStatus("choose a model");
    return;
  }
  if (!("gpu" in navigator)) {
    setModelStatus(" WebGPU unavailable ");
    return;
  }
  if (state.isModelLoading) return;

  state.isModelLoading = true;
  setModelStatus("initialising...");

  const loadBtn = document.getElementById("loadModelBtn");
  if (loadBtn) loadBtn.disabled = true;

  try {
    const webllm = await loadWebLLMModule();

    
    state.engine = await webllm.CreateMLCEngine(modelId, {
      initProgressCallback: (p) => {
      
        const msg = p?.text || p?.message || JSON.stringify(p);
        setModelStatus(msg);
      }
    });

    setModelStatus(`in charge: ${modelId}`);
  } catch (err) {
    console.error(err);
    setModelStatus(`Template loading error`);
  } finally {
    state.isModelLoading = false;
    if (loadBtn) loadBtn.disabled = false;
  }
}

async function sendToLLM(userText) {
  

  if (!state.engine) {
    setModelStatus("load a template first");
    return;
  }
  if (state.isGenerating) return;

  state.isGenerating = true;
  const sendBtn = document.getElementById("sendBtn");
  if (sendBtn) sendBtn.disabled = true;

  try {
  state.chatHistory.push({ role: "user", content: userText });
  renderChat();

  const assistantMsg = { role: "assistant", content: "" };
  state.chatHistory.push(assistantMsg);
  renderChat();

  const messagesForLLM = state.chatHistory.slice(0, -1).map(m => ({ ...m }));

  const mode = document.getElementById("chatMode")?.value || "qa";
  const ctxK = clampInt(document.getElementById("ctxK")?.value, 1, 20, 8);

  let evidence = [];
  if (state.vectorStore.length > 0) {
    evidence = await searchTopChunks(userText, ctxK);
  }
  const evidenceText = formatEvidence(evidence);

  const wrapped =
    mode === "review"
      ? buildReviewPrompt(userText, evidenceText)
      : buildQAPrompt(userText, evidenceText);

  const lastIdx = messagesForLLM.length - 1;
  if (messagesForLLM[lastIdx]?.role === "user") {
    messagesForLLM[lastIdx].content = wrapped;
  }

  const stream = await state.engine.chat.completions.create({
    messages: messagesForLLM,
    stream: true,
    temperature: 0.2,
  });

  let acc = "";
  for await (const chunk of stream) {
    acc += chunk.choices?.[0]?.delta?.content || "";
    assistantMsg.content = acc;
    renderChat();
  }
} catch (err) {
  console.error(err);
  const last = state.chatHistory[state.chatHistory.length - 1];
  if (last && last.role === "assistant") last.content = "[Generation error]";
  else state.chatHistory.push({ role: "assistant", content: "[Generation error]" });
  renderChat();
}


   finally {
    state.isGenerating = false;
    if (sendBtn) sendBtn.disabled = false;
  }
}








//UI wiring
const dropzone = $("dropzone");
const fileInput = $("fileInput");

dropzone.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropzone.classList.add("dragover");
});
dropzone.addEventListener("dragleave", () => {
  dropzone.classList.remove("dragover");
});
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("dragover");
  ingestPdfs(e.dataTransfer.files);
});

fileInput.addEventListener("change", (e) => {
  ingestPdfs(e.target.files);
  fileInput.value = "";
});

$("clearBtn").addEventListener("click", () => {
  state.pdfs = [];
  state.chunks = [];
  $("log").textContent = "";
  setStatus("");
  refreshCounts();
});

// boutons

const indexBtn = document.getElementById("indexBtn");
const searchBtn = document.getElementById("searchBtn");

if (indexBtn) {
  indexBtn.addEventListener("click", async () => {
    await buildVectorStore();
  });
}

if (searchBtn) {
  searchBtn.addEventListener("click", async () => {
    const q = (document.getElementById("queryInput")?.value || "").trim();
    const k = Number(document.getElementById("topK")?.value || 5);

    if (!q) {
      setStatus("Write a question.");
      return;
    }
    setStatus("Searching...");
    const results = await searchTopChunks(q, Math.max(1, Math.min(20, k)));
    renderSearchResults(results);
    setStatus("Search complete.");
  });
}

//init
refreshEmbedCount();
refreshCounts();
setStatus("Ready");
resetChat();
populateModelSelect();

const loadModelBtn = document.getElementById("loadModelBtn");
const modelSelect = document.getElementById("modelSelect");
const clearChatBtn = document.getElementById("clearChatBtn");
const sendBtn = document.getElementById("sendBtn");
const chatInput = document.getElementById("chatInput");

if (loadModelBtn) {
  loadModelBtn.addEventListener("click", async () => {
    await loadModel(modelSelect?.value || "");
  });
}

if (clearChatBtn) {
  clearChatBtn.addEventListener("click", () => {
    resetChat();
  });
}

async function handleSend() {
  const text = (chatInput?.value || "").trim();
  if (!text) return;
  chatInput.value = "";
  await sendToLLM(text);
}

if (sendBtn) sendBtn.addEventListener("click", handleSend);

if (chatInput) {
  chatInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") handleSend();
  });
}
