import os
import re
import chromadb
import requests
from flask import Flask, request, jsonify, render_template_string


# ═══════════════ НАСТРОЙКИ ═══════════════
KB_FOLDER = "knowledge_base"
DB_FOLDER = "./owl_db"
COLLECTION = "owl_kb"
MODEL = "qwen2.5:1.5b"
OLLAMA = "http://localhost:11434/api/generate"

PART_SIZE = 420
PART_OVERLAP = 90
TAKE_TOP = 4
MAX_DIST = 1.2
PORT = 8082


# ═══════════════ ЧАНКИНГ ═══════════════
def cut_text(text, size=PART_SIZE, overlap=PART_OVERLAP):
    """Режет текст на чанки."""
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []

    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    parts, buf = [], ""

    for p in paras:
        if len(p) > size:
            sents = re.split(r"(?<=[.!?])\s+", p)
            for s in sents:
                if len(buf) + len(s) + 1 <= size:
                    buf = (buf + " " + s).strip()
                else:
                    if buf:
                        parts.append(buf)
                    while len(s) > size:
                        parts.append(s[:size])
                        s = s[size - overlap:]
                    buf = s
        else:
            if len(buf) + len(p) + 2 <= size:
                buf = (buf + "\n\n" + p).strip()
            else:
                if buf:
                    parts.append(buf)
                buf = p
    if buf:
        parts.append(buf)

    if overlap > 0 and len(parts) > 1:
        glued = [parts[0]]
        for i in range(1, len(parts)):
            glued.append((parts[i - 1][-overlap:] + " " + parts[i]).strip())
        parts = glued
    return parts


# ═══════════════ БАЗА ЗНАНИЙ ═══════════════
def build_db():
    """Загружает .txt в ChromaDB по частям."""
    client = chromadb.PersistentClient(path=DB_FOLDER)
    coll = client.get_or_create_collection(COLLECTION)

    if coll.count() > 0:
        print(f"🦉 База готова: {coll.count()} частей")
        return coll

    docs, ids, metas = [], [], []
    for name in sorted(os.listdir(KB_FOLDER)):
        if not name.endswith(".txt"):
            continue
        with open(os.path.join(KB_FOLDER, name), "r", encoding="utf-8") as f:
            raw = f.read()
        chunks = cut_text(raw)
        for i, ch in enumerate(chunks):
            docs.append(ch)
            ids.append(f"{name}::часть{i}")
            metas.append({"file": name, "part": i})
        print(f"  📄 {name} → {len(chunks)} частей")

    if not docs:
        print("⚠️  knowledge_base/ пуста")
        return coll

    coll.add(documents=docs, ids=ids, metadatas=metas)
    print(f"🦉 Загружено частей: {len(docs)}")
    return coll


def find_parts(coll, question, top=TAKE_TOP, max_d=MAX_DIST):
    """Ищет top частей, отбрасывает далёкие."""
    res = coll.query(
        query_texts=[question],
        n_results=top,
        include=["documents", "metadatas", "distances"],
    )
    found = []
    if not res or not res["documents"] or not res["documents"][0]:
        return found

    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        if dist <= max_d:
            found.append({
                "text": doc,
                "file": meta.get("file", "?"),
                "part": meta.get("part", 0),
            })
    return found


# ═══════════════ ЗАПРОС К МОДЕЛИ ═══════════════
def get_reply(question, parts):
    """Гибридный ответ: по базе или из знаний модели."""
    if parts:
        ctx = "\n\n———\n\n".join(
            f"[{p['file']} / часть {p['part']}]\n{p['text']}" for p in parts
        )
        prompt = (
            "Ты — Совушка, помощник студента на демэкзамене 09.02.13.\n"
            "Отвечай по-русски. Сначала опирайся на фрагменты ниже.\n"
            "Если во фрагментах нет ответа, но ты знаешь — ответь и допиши "
            "«🧠 (из общих знаний, нет в базе)».\n"
            "Если не знаешь — «Не знаю».\n"
            "Формат: Markdown (списки, **жирный**, `код`, ```блоки```).\n\n"
            f"ФРАГМЕНТЫ:\n{ctx}\n\n"
            f"ВОПРОС: {question}\n\nОТВЕТ:"
        )
    else:
        prompt = (
            "Ты — Совушка, помощник студента на демэкзамене 09.02.13 "
            "(Python, ML, NLP, Git, SQL, RAG).\n"
            "В базе знаний ничего нет — ответь из своих знаний.\n"
            "Если вопрос не по теме — вежливо скажи об этом.\n"
            "Если не знаешь — «Не знаю».\n"
            "В конце допиши «🧠 (из общих знаний, нет в базе)».\n"
            "Формат: Markdown.\n\n"
            f"ВОПРОС: {question}\n\nОТВЕТ:"
        )

    try:
        r = requests.post(
            OLLAMA,
            json={"model": MODEL, "prompt": prompt, "stream": False},
            timeout=180,
        )
        return r.json().get("response", "")
    except Exception as e:
        return f"⚠️ Ollama недоступна: {e}. Запусти `ollama serve`."


# ═══════════════ FLASK ═══════════════
app = Flask(__name__)
coll = build_db()


@app.route("/")
def home():
    return render_template_string(HTML)


@app.route("/ask", methods=["POST"])
def ask():
    q = request.json.get("question", "").strip()
    if not q:
        return jsonify({"answer": "Пустой вопрос", "sources": [], "mode": "general"})

    parts = find_parts(coll, q)
    reply = get_reply(q, parts)

    if parts:
        return jsonify({
            "answer": reply,
            "sources": [f"{p['file']}::часть{p['part']}" for p in parts],
            "mode": "rag",
        })
    return jsonify({"answer": reply, "sources": [], "mode": "general"})


# ═══════════════ HTML ═══════════════
HTML = r"""
<!DOCTYPE html>
<html lang="ru" data-theme="dark">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Совушка · помощник на экзамене</title>
<style>
:root {
  --bg: #1a1207;
  --side: #241a0c;
  --chat: #1a1207;
  --bubble: #2e2210;
  --input: #2e2210;
  --line: #4a3819;
  --ink: #f6ead1;
  --dim: #b8a077;
  --brand: #f59e0b;
  --brand-2: #d97706;
  --warn: #fb923c;
  --code: #120b03;
}
[data-theme="light"] {
  --bg: #fffbf2;
  --side: #fdf3e0;
  --chat: #ffffff;
  --bubble: #fdf3e0;
  --input: #fdf3e0;
  --line: #e8d4a8;
  --ink: #2e2210;
  --dim: #7a6338;
  --brand: #d97706;
  --brand-2: #b45309;
  --warn: #ea580c;
  --code: #2e2210;
}
* { margin: 0; padding: 0; box-sizing: border-box; }
html, body { height: 100%; }
body {
  font-family: "Segoe UI", Roboto, sans-serif;
  background: var(--bg); color: var(--ink);
  display: flex; height: 100vh; overflow: hidden;
}
aside {
  width: 280px; background: var(--side);
  border-right: 1px solid var(--line);
  display: flex; flex-direction: column; transition: margin 0.25s;
}
aside.hide { margin-left: -280px; }
aside header { padding: 16px; border-bottom: 1px solid var(--line); }
.brand { font-size: 1.05em; font-weight: 700; margin-bottom: 12px; }
.add {
  width: 100%; padding: 11px; background: var(--brand); color: #fff;
  border: none; border-radius: 8px; font-weight: 600; cursor: pointer;
}
.add:hover { background: var(--brand-2); }
#list { flex: 1; overflow-y: auto; padding: 8px; }
.chat {
  padding: 10px 12px; border-radius: 8px; cursor: pointer;
  display: flex; align-items: center; gap: 6px; margin-bottom: 4px;
  font-size: 0.9em;
}
.chat:hover { background: rgba(245,158,11,0.1); }
.chat.on { background: rgba(245,158,11,0.2); color: var(--brand); }
.chat .t { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.chat .x { display: none; gap: 2px; }
.chat:hover .x { display: flex; }
.chat button {
  background: none; border: none; color: var(--dim); cursor: pointer;
  padding: 2px 4px; border-radius: 4px; font-size: 0.85em;
}
aside footer {
  padding: 12px 16px; border-top: 1px solid var(--line);
  display: flex; justify-content: space-between; align-items: center;
  font-size: 0.78em; color: var(--dim);
}
#themeBtn {
  background: none; border: 1px solid var(--line); color: var(--ink);
  padding: 5px 9px; border-radius: 6px; cursor: pointer;
}
main { flex: 1; display: flex; flex-direction: column; background: var(--chat); min-width: 0; }
.top {
  padding: 12px 20px; border-bottom: 1px solid var(--line);
  display: flex; align-items: center; gap: 12px; background: var(--side);
}
#burger {
  background: none; border: none; color: var(--ink);
  font-size: 1.3em; cursor: pointer; padding: 4px 8px;
}
.dot {
  width: 8px; height: 8px; border-radius: 50%; background: var(--brand);
  animation: blink 2s infinite;
}
@keyframes blink { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
#title { font-size: 0.92em; color: var(--dim); font-weight: 600; }
#scroll { flex: 1; overflow-y: auto; padding: 20px; }
#flow { max-width: 820px; margin: 0 auto; display: flex; flex-direction: column; gap: 18px; }
.msg { display: flex; gap: 12px; animation: pop 0.2s ease; }
@keyframes pop { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: none; } }
.ava {
  width: 32px; height: 32px; border-radius: 6px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center; color: #fff;
}
.msg.me .ava { background: #f59e0b; }
.msg.ai .ava { background: #d97706; }
.msg .col { flex: 1; min-width: 0; padding-top: 3px; }
.who { font-size: 0.8em; font-weight: 600; color: var(--dim); margin-bottom: 4px; }
.txt { line-height: 1.65; font-size: 0.95em; word-wrap: break-word; }
.txt p { margin-bottom: 10px; }
.txt ul { margin: 8px 0 8px 22px; }
.txt code {
  background: var(--code); padding: 2px 6px; border-radius: 4px;
  font-family: "Courier New", monospace; color: #fbbf24; font-size: 0.88em;
}
.txt pre {
  background: var(--code); padding: 14px; border-radius: 8px;
  overflow-x: auto; margin: 10px 0; border: 1px solid var(--line);
}
.txt pre code { background: transparent; color: #e5e7eb; padding: 0; }
.src {
  margin-top: 12px; padding: 10px 12px; background: rgba(245,158,11,0.12);
  border-left: 3px solid var(--brand); border-radius: 6px;
  font-size: 0.82em; color: var(--dim);
}
.src b { color: var(--brand); }
.src ul { margin: 6px 0 0 18px; }
.src.free { background: rgba(251,146,60,0.12); border-left-color: var(--warn); font-style: italic; }
.tag {
  display: inline-block; font-size: 0.7em; font-weight: 600;
  padding: 2px 8px; border-radius: 10px; margin-left: 8px;
}
.tag.rag { background: rgba(245,158,11,0.2); color: #fbbf24; }
.tag.free { background: rgba(251,146,60,0.2); color: #fdba74; }
.dots { display: inline-flex; gap: 4px; padding: 8px 0; }
.dots span {
  width: 6px; height: 6px; background: var(--dim); border-radius: 50%;
  animation: jump 1.2s infinite;
}
.dots span:nth-child(2) { animation-delay: 0.2s; }
.dots span:nth-child(3) { animation-delay: 0.4s; }
@keyframes jump { 0%,60%,100% { transform: none; opacity: 0.4; } 30% { transform: translateY(-6px); opacity: 1; } }
.hello { max-width: 820px; margin: 0 auto; text-align: center; padding: 50px 20px 20px; }
.hello .big { font-size: 3.5em; margin-bottom: 12px; }
.hello h1 {
  font-size: 1.7em; margin-bottom: 8px;
  background: linear-gradient(135deg, #f59e0b, #fb923c);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
  background-clip: text;
}
.hello p { color: var(--dim); margin-bottom: 26px; }
.cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 10px; }
.card {
  background: var(--bubble); border: 1px solid var(--line);
  padding: 14px; border-radius: 10px; cursor: pointer;
  text-align: left; font-size: 0.88em; color: var(--ink);
  transition: all 0.15s;
}
.card:hover { border-color: var(--brand); transform: translateY(-2px); }
.composer { padding: 16px 20px 20px; background: var(--chat); }
.box {
  max-width: 820px; margin: 0 auto; display: flex; gap: 8px;
  background: var(--input); border: 1px solid var(--line);
  border-radius: 12px; padding: 8px;
}
.box:focus-within { border-color: var(--brand); }
#q {
  flex: 1; background: none; border: none; outline: none;
  color: var(--ink); font-size: 0.95em; padding: 8px 10px;
  resize: none; max-height: 200px; font-family: inherit;
}
#go {
  background: var(--brand); color: #fff; border: none;
  padding: 0 18px; border-radius: 8px; cursor: pointer; font-weight: 600;
}
#go:hover { background: var(--brand-2); }
#go:disabled { background: var(--line); cursor: not-allowed; }
.tip { max-width: 820px; margin: 8px auto 0; font-size: 0.74em; color: var(--dim); text-align: center; }
@media (max-width: 768px) {
  aside { position: fixed; left: 0; top: 0; bottom: 0; z-index: 100; }
  aside.hide { margin-left: 0; }
}
</style>
</head>
<body>

<aside id="side">
  <header>
    <div class="brand">🦉 Совушка</div>
    <button class="add" onclick="newChat()">＋ Новый диалог</button>
  </header>
  <div id="list"></div>
  <footer>
    <span>Qwen · RAG</span>
    <button id="themeBtn" onclick="flipTheme()">🌙</button>
  </footer>
</aside>

<main>
  <div class="top">
    <button id="burger" onclick="toggleSide()">☰</button>
    <span class="dot"></span>
    <span id="title">Новый чат</span>
  </div>
  <div id="scroll"><div id="flow"></div></div>
  <div class="composer">
    <div class="box">
      <textarea id="q" rows="1" placeholder="Спроси про билеты…"></textarea>
      <button id="go" onclick="fire()">Спросить</button>
    </div>
    <div class="tip">Enter — спросить · Shift+Enter — перенос строки</div>
  </div>
</main>

<script>
const KEY = "owl_history";
let store = [], current = null, busy = false;

function boot() {
  try { store = JSON.parse(localStorage.getItem(KEY)) || []; }
  catch { store = []; }
  if (!store.length) newChat();
  else { current = store[0].id; drawList(); drawFlow(); }
}
function save() { localStorage.setItem(KEY, JSON.stringify(store)); }
function newChat() {
  const c = { id: "owl_" + Date.now(), title: "Новый чат", msgs: [] };
  store.unshift(c); current = c.id; save(); drawList(); drawFlow();
  document.getElementById("q").focus();
}
function openChat(id) { current = id; drawList(); drawFlow(); }
function dropChat(id, ev) {
  ev.stopPropagation();
  if (!confirm("Удалить диалог?")) return;
  store = store.filter(c => c.id !== id);
  if (current === id) current = store.length ? store[0].id : (newChat(), current);
  save(); drawList(); drawFlow();
}
function nameChat(id, ev) {
  ev.stopPropagation();
  const c = store.find(x => x.id === id); if (!c) return;
  const v = prompt("Название:", c.title);
  if (v && v.trim()) { c.title = v.trim(); save(); drawList(); setTitle(); }
}
function active() { return store.find(c => c.id === current); }
function drawList() {
  document.getElementById("list").innerHTML = store.map(c => `
    <div class="chat ${c.id === current ? 'on' : ''}" onclick="openChat('${c.id}')">
      <span class="t">🦉 ${esc(c.title)}</span>
      <span class="x">
        <button onclick="nameChat('${c.id}', event)">✏️</button>
        <button onclick="dropChat('${c.id}', event)">🗑️</button>
      </span>
    </div>`).join("");
  setTitle();
}
function setTitle() {
  const c = active();
  document.getElementById("title").textContent = c ? c.title : "Новый чат";
}
function drawFlow() {
  const c = active(), flow = document.getElementById("flow");
  if (!c || !c.msgs.length) {
    flow.innerHTML = `
      <div class="hello">
        <div class="big">🦉</div>
        <h1>Что разбираем сегодня?</h1>
        <p>Спроси про билеты — отвечу и покажу фрагменты</p>
        <div class="cards">
          <button class="card" onclick="ask('Что такое CountVectorizer?')">📊 CountVectorizer</button>
          <button class="card" onclick="ask('Как делается калибровка модели?')">🎯 Калибровка</button>
          <button class="card" onclick="ask('Какие метрики качества бывают?')">📈 Метрики</button>
          <button class="card" onclick="ask('Что такое ChromaDB?')">🗄 ChromaDB</button>
          <button class="card" onclick="ask('Как работает SQLite в Python?')">🐍 SQLite</button>
          <button class="card" onclick="ask('Что нужно для оценки 5?')">🏆 Что нужно на «5»?</button>
        </div>
      </div>`;
    return;
  }
  flow.innerHTML = c.msgs.map(m => {
    const me = m.who === "me";
    let tag = "", src = "";
    if (!me && m.mode) {
      if (m.mode === "rag") {
        tag = `<span class="tag rag">📚 из базы</span>`;
        src = `<div class="src"><b>📚 Фрагменты:</b><ul>` +
          (m.src||[]).map(s => `<li><code>${esc(s)}</code></li>`).join("") + `</ul></div>`;
      } else {
        tag = `<span class="tag free">🧠 из знаний</span>`;
        src = `<div class="src free">В базе ничего не нашлось — ответ из знаний модели.</div>`;
      }
    }
    return `
      <div class="msg ${me ? 'me' : 'ai'}">
        <div class="ava">${me ? '👩‍🎓' : '🦉'}</div>
        <div class="col">
          <div class="who">${me ? 'Студентка' : 'Совушка'} ${tag}</div>
          <div class="txt">${me ? esc(m.text) : md(m.text)}</div>
          ${src}
        </div>
      </div>`;
  }).join("");
  const sc = document.getElementById("scroll");
  sc.scrollTop = sc.scrollHeight;
}
async function fire() {
  if (busy) return;
  const ta = document.getElementById("q");
  const text = ta.value.trim(); if (!text) return;
  const c = active(); if (!c) return;

  c.msgs.push({ who: "me", text });
  if (c.msgs.length === 1) c.title = text.length > 30 ? text.slice(0,30)+"…" : text;
  save(); drawList(); drawFlow();
  ta.value = ""; ta.style.height = "auto";
  busy = true; document.getElementById("go").disabled = true;

  const flow = document.getElementById("flow");
  const wait = document.createElement("div");
  wait.className = "msg ai"; wait.id = "wait";
  wait.innerHTML = `<div class="ava">🦉</div><div class="col"><div class="who">Совушка</div><div class="dots"><span></span><span></span><span></span></div></div>`;
  flow.appendChild(wait);
  document.getElementById("scroll").scrollTop = 1e9;

  try {
    const r = await fetch("/ask", {
      method: "POST", headers: {"Content-Type":"application/json"},
      body: JSON.stringify({ question: text })
    });
    const d = await r.json();
    c.msgs.push({ who: "bot", text: d.answer || "…", src: d.sources || [], mode: d.mode || "rag" });
    save(); drawList(); drawFlow();
  } catch {
    c.msgs.push({ who: "bot", text: "⚠️ Нет связи с Ollama. Запусти `ollama serve`.", src: [], mode: "free" });
    save(); drawFlow();
  } finally {
    busy = false; document.getElementById("go").disabled = false;
    const w = document.getElementById("wait"); if (w) w.remove();
    ta.focus();
  }
}
function ask(t) { document.getElementById("q").value = t; fire(); }
function md(s) {
  let h = esc(s);
  h = h.replace(/```(\w*)\n([\s\S]*?)```/g, (_, l, c) => `<pre><code>${c.trim()}</code></pre>`);
  h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
  h = h.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
  h = h.replace(/\*([^*]+)\*/g, "<em>$1</em>");
  h = h.replace(/^\s*[-*] (.+)$/gm, "<li>$1</li>");
  h = h.replace(/(<li>.*<\/li>\n?)+/g, m => `<ul>${m}</ul>`);
  h = h.split(/\n{2,}/).map(p =>
    /^<(ul|pre|li|h[1-6])/.test(p.trim()) ? p : `<p>${p.replace(/\n/g,"<br>")}</p>`
  ).join("");
  return h;
}
function esc(s) {
  return s ? String(s).replace(/&/g,"&amp;").replace(/</g,"&lt;")
    .replace(/>/g,"&gt;").replace(/"/g,"&quot;").replace(/'/g,"&#039;") : "";
}
function toggleSide() { document.getElementById("side").classList.toggle("hide"); }
function flipTheme() {
  const r = document.documentElement;
  const n = r.getAttribute("data-theme") === "dark" ? "light" : "dark";
  r.setAttribute("data-theme", n);
  localStorage.setItem("owl_theme", n);
  document.getElementById("themeBtn").textContent = n === "dark" ? "🌙" : "☀️";
}
document.getElementById("q").addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); fire(); }
});
document.getElementById("q").addEventListener("input", function() {
  this.style.height = "auto";
  this.style.height = Math.min(this.scrollHeight, 200) + "px";
});
const savedTheme = localStorage.getItem("owl_theme") || "dark";
document.documentElement.setAttribute("data-theme", savedTheme);
document.getElementById("themeBtn").textContent = savedTheme === "dark" ? "🌙" : "☀️";
boot();
</script>
</body>
</html>
"""


# ═══════════════ ЗАПУСК ═══════════════
if __name__ == "__main__":
    app.run(host="0.0.0.0", port=PORT, debug=False)
