"""AYUR AI - source-traceable Ayurveda search (starter prototype).

Rule: shlokas and references are only ever printed from data.csv.
AyurParam never supplies them.
"""
import base64
import csv
import html
import os
import re
import time
import traceback
import unicodedata
from urllib.parse import quote

try:
    import spaces  # available on Hugging Face ZeroGPU; must be imported before torch
except ImportError:
    spaces = None

import gradio as gr

MODEL_NAME = "bharatgenai/AyurParam"
NOT_FOUND = "**No evidence found** in this collection for this search."
DISCLAIMER = (
    "For study and research only. Not for diagnosis, treatment or dosage. "
    "Consult a qualified Vaidya."
)


# ---------- data ----------
def load_records(path="data.csv"):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    records = []
    for number, row in enumerate(rows, start=1):
        record = {k.strip(): (v or "").strip() for k, v in row.items() if k}
        if record.get("dravya"):
            record["id"] = f"P{number}"
            records.append(record)
    return records


RECORDS = load_records()


# ---------- search ----------
def normalise(text):
    """Make spellings comparable: Ashwagandha, ashvagandha, aśvagandhā."""
    text = unicodedata.normalize("NFKD", text.lower())
    text = re.sub(r"[̀-ͯ]", "", text)  # Latin accents only, keeps Hindi matras
    text = text.replace("sh", "s").replace("w", "v")
    text = re.sub(r"[?!.,;:()\"'।॥-]", " ", text)
    return " ".join(text.split())


def names_of(record):
    names = [record["dravya"]] + record.get("synonyms", "").split(";")
    return [n for n in (normalise(x) for x in names) if n]


def search(query):
    padded = f" {normalise(query or '')} "
    return [r for r in RECORDS if any(f" {name} " in padded for name in names_of(r))]


# ---------- display ----------
def safe(value):
    value = html.escape(value or "Not recorded")
    return value.replace("|", "&#124;").replace("\n", " ")


def card(record):
    checked = record.get("checked_by")
    status = f"Checked by {safe(checked)}" if checked else "Source linked · Expert review pending"
    reference = ", ".join(
        safe(record.get(k)) for k in ("book", "sthana", "chapter", "shloka_number")
    )
    lines = [
        f"### {safe(record['dravya'])}  `{record['id']}`",
        f"**Reference (book, sthana, chapter, shloka):** {reference}",
        f"**Edition:** {safe(record.get('edition'))}  |  **Status:** {status}",
        f"> {safe(record.get('sanskrit'))}",
        f"**Hindi:** {safe(record.get('hindi'))}",
        f"**English:** {safe(record.get('english'))}",
        f"**Rasa:** {safe(record.get('rasa'))} | **Guna:** {safe(record.get('guna'))} | "
        f"**Virya:** {safe(record.get('virya'))} | **Vipaka:** {safe(record.get('vipaka'))}",
        f"**Safety note:** {safe(record.get('safety'))}",
    ]
    return "\n\n".join(lines)


def shared_passages(records):
    """Stored passages where the same line also names another herb."""
    blocks = []
    for r in records:
        others = sorted(
            {
                o["dravya"]
                for o in RECORDS
                if o.get("sanskrit") == r.get("sanskrit") and o["dravya"] != r["dravya"]
            }
        )
        if others:
            blocks.append(
                f"**{safe(r.get('book'))} {safe(r.get('chapter'))}/{safe(r.get('shloka_number'))}** "
                f"`{r['id']}`\n\nAlso names: **{', '.join(safe(o) for o in others)}**\n\n"
                f"> {safe(r.get('sanskrit'))}"
            )
    if not blocks:
        return "No stored passage names this herb together with another stored herb."
    title = "### Similar passages: lines shared with other herbs"
    return "\n\n".join([title] + blocks)


def comparison(records):
    shared = shared_passages(records)
    books = {r.get("book") for r in records}
    if len(books) < 2:
        return shared + "\n\n*Comparison between books needs passages from a second book.*"
    # One row per book, so many texts stay readable.
    fields = ["rasa", "guna", "virya", "vipaka"]
    rows = []
    for name in sorted(books):
        values = []
        for field in fields:
            found = [r.get(field) for r in records if r.get("book") == name and r.get(field)]
            values.append("; ".join(dict.fromkeys(found)))
        if any(values):
            rows.append((name, values))
    header = "| Book | Rasa | Guna | Virya | Vipaka |\n|---|---|---|---|---|"
    body = [f"| {safe(n)} | " + " | ".join(safe(v) for v in vals) + " |" for n, vals in rows]
    # Mata-bheda: point out where the stored Virya or Vipaka entries differ.
    notes = []
    for index, label in ((2, "Virya"), (3, "Vipaka")):
        said = {vals[index].split(" (")[0] for _, vals in rows if vals[index]}
        if len(said) > 1:
            notes.append(f"⚠️ **Books differ on {label}:** {safe(', '.join(sorted(said)))}.")
    return "\n\n".join(["### Between books", "\n".join([header] + body)] + notes + [shared])


# ---------- AyurParam ----------
tokenizer = model = None
model_error = ""
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available() and spaces is None:
        raise RuntimeError("no GPU available")
    token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, token=token, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME, token=token, trust_remote_code=True, torch_dtype=torch.bfloat16
    ).to("cuda")
    model.eval()
except Exception as error:  # search must keep working without the model
    model = None
    model_error = f"{type(error).__name__}: {error}"
    print("AyurParam not loaded:", model_error)
    traceback.print_exc()


def generate(prompt):
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1700).to("cuda")
    output = model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_new_tokens=200,
        do_sample=False,
        eos_token_id=tokenizer.eos_token_id,
        use_cache=False,
    )
    new_tokens = output[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


if spaces is not None:
    generate = spaces.GPU(duration=60)(generate)


PROPERTY_WORDS = set(
    "sweet sour salty pungent bitter astringent heavy light cold cool cooling hot heating "
    "warm unctuous oily dry sharp soft vata pitta kapha madhura amla lavana katu tikta "
    "kashaya guru laghu snigdha ruksha ushna sheeta tikshna mridu rasayana balya vrishya".split()
)


def unsupported_properties(answer, context):
    """Property words the AI used that the retrieved records do not contain."""
    used = set(re.findall(r"[a-z]+", answer.lower()))
    given = set(re.findall(r"[a-z]+", context.lower()))
    return sorted((used & PROPERTY_WORDS) - given)


def explain(query, matches):
    records = [r for r in matches if r.get("checked_by")][:4]
    if not records:
        return "No human-checked passage is available, so no AI explanation is given."
    if model is None:
        return "AyurParam is not loaded, so no AI explanation is available."
    context = " ".join(
        f"{r['dravya']}: {r.get('english', '')} Rasa {r.get('rasa', '')}. "
        f"Guna {r.get('guna', '')}. Virya {r.get('virya', '')}. Vipaka {r.get('vipaka', '')}."
        for r in records
    )
    question = (
        "Using only the context, explain in simple English in three sentences. "
        f"Do not give dosage or treatment. Question: {query}"
    )
    try:
        answer = generate(f"<context> {context} <user> {question} <assistant>")
    except Exception as error:
        return f"AyurParam could not answer right now ({type(error).__name__})."
    # Safety gate: block anything that looks like a quotation, reference or dose.
    if not answer or re.search(r"[ऀ-ॿ]|\d", answer):
        return "The AI answer was blocked by the safety check. Please read the passages above."
    if unsupported_properties(answer, context):
        return "The AI answer was blocked because it added properties not found in the passages."
    sources = ", ".join(r["id"] for r in records)
    return (
        f"**AI-generated explanation (please verify against {sources}):**\n\n"
        f"{html.escape(answer)}"
    )


# ---------- Ask AyurParam ----------
# Everyday words in a question, mapped to the Charaka group they point to.
TOPICS = {
    "Trishnanigrahana": "thirst प्यास तृष्णा",
    "Kasahara": "cough खांसी खाँसी कास",
    "Jvarahara": "fever बुखार ज्वर",
    "Balya": "strength strengthening बल बल्य",
    "Brimhaniya": "nourishing nourish weight बृंहण",
    "Dipaniya": "digestion appetite पाचन भूख दीपन",
    "Kushthaghna": "skin त्वचा कुष्ठ",
    "Dahaprashamana": "burning जलन दाह",
    "Hikkanigrahana": "hiccup hiccups हिचकी हिक्का",
    "Kanthya": "throat voice गला कण्ठ",
    "Shitaprashamana": "cold chills ठंड शीत",
    "Shulaprashamana": "pain colic दर्द शूल",
    "Arshoghna": "piles haemorrhoids hemorrhoids बवासीर अर्श",
    "Vayahsthapana": "ageing aging वयःस्थापन",
}


def topics_in(question):
    padded = f" {normalise(question)} "
    return [
        group
        for group, words in TOPICS.items()
        if any(f" {normalise(w)} " in padded for w in words.split() + [group])
    ]


def about(record, group):
    """A record matches a topic by its Charaka group or by a word in its English note."""
    if group in record.get("shloka_number", ""):
        return True
    english = record.get("english", "").lower()
    words = [w for w in TOPICS[group].split() if w.isascii()]
    return any(re.search(rf"\b{re.escape(w)}\b", english) for w in words)


def guess_dravya(question):
    """Ask AyurParam which stored herb is meant. Only a stored name is accepted."""
    if model is None:
        return None
    names = sorted({r["dravya"] for r in RECORDS})
    prompt = (
        f"<user> Question: {question} Which one of these herbs does the question name: "
        f"{', '.join(names)}? Reply with one herb name, or none. <assistant>"
    )
    try:
        answer = generate(prompt).lower()
    except Exception:
        return None
    found = [n for n in names if n.lower() in answer]
    return found[0] if len(found) == 1 else None


def short_card(record):
    status = f"Checked by {safe(record['checked_by'])}" if record.get("checked_by") else "Source linked · Expert review pending"
    return (
        f"**{safe(record['dravya'])}** `{record['id']}`: {safe(record.get('book'))}, "
        f"{safe(record.get('sthana'))} {safe(record.get('chapter'))}/"
        f"{safe(record.get('shloka_number'))} ({status})\n\n"
        f"> {safe(record.get('sanskrit'))}\n\n{safe(record.get('english'))}"
    )


def ask(question):
    question = (question or "").strip()
    if not question:
        return "Type a question, for example: What does Charaka say about Giloy for thirst?"
    matches = search(question)
    if not matches:
        guess = guess_dravya(question)
        if guess:
            return (
                f"{NOT_FOUND}\n\nAyurParam's unverified guess is that you may mean "
                f"**{safe(guess)}**. If so, ask again using that name."
            )
        return NOT_FOUND
    wanted = topics_in(question)
    if wanted:
        matches = [r for r in matches if any(about(r, g) for g in wanted)]
        if not matches:
            return (
                "**No evidence found:** no stored passage links this herb to "
                f"{', '.join(wanted)}."
            )
    found = "\n\n---\n\n".join(short_card(r) for r in matches)
    return f"### Passages from the collection\n\n{found}\n\n### AyurParam\n\n{explain(question, matches)}"


# ---------- screen ----------
# Main view: texts most used for study. Everything else opens in a pop-up.
MAIN_SOURCES = [("Bhavaprakasha Nighantu", 1), ("Charaka Samhita", 2), ("Dhanvantari Nighantu", 1)]
NIIMH = "https://niimh.nic.in/ebooks/e-Nighantu/{}/?mod=read"
SOURCE_LINKS = {
    "Charaka Samhita": "https://www.carakasamhitaonline.com/index.php/Shadvirechanashatashritiya_Adhyaya",
    "Bhavaprakasha Nighantu": NIIMH.format("bhavaprakashanighantu"),
    "Dhanvantari Nighantu": NIIMH.format("dhanvantarinighantu"),
    "Kaiyadeva Nighantu": NIIMH.format("kaiyadevanighantu"),
    "Madanapala Nighantu": NIIMH.format("madanapalanighantu"),
    "Raja Nighantu": NIIMH.format("rajanighantu"),
    "Laghu Nighantu": NIIMH.format("laghunighantu"),
}


def split_sources(records):
    main = []
    for book, limit in MAIN_SOURCES:
        main += [r for r in records if r.get("book") == book][:limit]
    if not main:
        main = records[:3]
    return main, [r for r in records if r not in main]


def reference_of(record):
    parts = [record.get(k) for k in ("book", "sthana", "chapter", "shloka_number")]
    return ", ".join(html.escape(p) for p in parts if p)


def card_html(record):
    checked = record.get("checked_by")
    status = f"✅ Checked by {html.escape(checked)}" if checked else "Source linked · Expert review pending"
    shloka = html.escape(record.get("sanskrit", "")).replace("\n", "<br>")
    link = SOURCE_LINKS.get(record.get("book"))
    source = f"<p><a href='{link}' target='_blank' rel='noopener'>Open source page ↗</a></p>" if link else ""
    properties = " | ".join(
        f"<b>{name.title()}:</b> {html.escape(record.get(name) or 'Not recorded')}"
        for name in ("rasa", "guna", "virya", "vipaka")
    )
    return (
        f"<h3>{html.escape(record['dravya'])} <small>{record['id']}</small></h3>"
        f"<p><b>Reference:</b> {reference_of(record)}</p>"
        f"<p><b>Edition:</b> {html.escape(record.get('edition', ''))}<br><b>Status:</b> {status}</p>"
        f"<blockquote>{shloka}</blockquote>"
        f"<p><b>In simple words:</b> {html.escape(record.get('english', ''))}</p>"
        f"<p><b>सरल हिन्दी:</b> {html.escape(record.get('hindi', ''))}</p>"
        f"<p>{properties}</p>"
        f"<p><b>Safety note:</b> {html.escape(record.get('safety') or 'Not recorded')}</p>"
        f"{source}"
    )


def passages_html(records):
    main, others = split_sources(records)
    page = "<h2>📖 Main passages</h2>"
    page += "".join(f"<div class='passage'>{card_html(r)}</div>" for r in main)
    if others:
        tiles, popups = "", ""
        for r in others:
            box = f"ref-{r['id']}"
            tiles += (
                f"<button class='tile' popovertarget='{box}'><b>{html.escape(r.get('book', ''))}</b>"
                f"<span>{html.escape(r.get('shloka_number', ''))}</span></button>"
            )
            popups += (
                f"<div id='{box}' class='popup' popover>"
                f"<button class='close' popovertarget='{box}' popovertargetaction='hide'>✕ Close</button>"
                f"{card_html(r)}</div>"
            )
        page += f"<h2>🔗 Other references ({len(others)}): tap a box</h2>"
        page += f"<div class='tiles'>{tiles}</div>{popups}"
    return page


def run_search(query):
    records = search(query)
    if not records:
        return "<p><b>No evidence found</b> in this collection for this search.</p>", ""
    return passages_html(records), comparison(records)


# ---------- redesigned interface ----------
IDENTITY = {
    "Ashwagandha": ("अश्वगन्धा", "Withania somnifera", "Winter cherry", "Solanaceae"),
    "Guduchi": ("गुडूची", "Tinospora cordifolia", "Giloy", "Menispermaceae"),
    "Haritaki": ("हरीतकी", "Terminalia chebula", "Chebulic myrobalan", "Combretaceae"),
    "Amalaki": ("आमलकी", "Phyllanthus emblica", "Indian gooseberry", "Phyllanthaceae"),
    "Pippali": ("पिप्पली", "Piper longum", "Long pepper", "Piperaceae"),
}


def names_in(records):
    return list(dict.fromkeys(r["dravya"] for r in records))


def profile_html(name):
    records = [r for r in RECORDS if r["dravya"] == name]
    best = next((r for r in records if r.get("book") == "Bhavaprakasha Nighantu"), records[0])
    sanskrit, botanical, common, family = IDENTITY.get(name, ("", "", "", ""))
    pills = "".join(
        f"<div class='pill'><small>{label}</small><b>{html.escape(best.get(key) or 'Not recorded')}</b></div>"
        for label, key in (("Rasa", "rasa"), ("Guna", "guna"), ("Virya", "virya"), ("Vipaka", "vipaka"))
    )
    status = "Checked by " + html.escape(best["checked_by"]) if best.get("checked_by") else "Source linked · Expert review pending"
    return (
        f"<div class='profile'><h2>{html.escape(name)} <span>{sanskrit}</span></h2>"
        f"<p><i>{botanical}</i> · {common} · {family}<br><small>Botanical identity: to be confirmed "
        "from a standard botanical reference.</small></p>"
        f"<div class='pills'>{pills}</div>"
        f"<p>{html.escape(best.get('english', ''))}</p>"
        f"<p><small>Source: {reference_of(best)} · {status}</small></p></div>"
    )


def compare_names(names):
    lines = ["| Herb | Rasa | Guna | Virya | Vipaka | Source |", "|---|---|---|---|---|---|"]
    for name in names:
        records = [r for r in RECORDS if r["dravya"] == name]
        best = next((r for r in records if r.get("book") == "Bhavaprakasha Nighantu"), records[0])
        cells = [safe(best.get(k)) for k in ("rasa", "guna", "virya", "vipaka", "book")]
        lines.append(f"| {safe(name)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def related_to(name):
    """Herbs named in the same stored Charaka lines, most shared first."""
    mine = {r.get("sanskrit") for r in RECORDS if r["dravya"] == name}
    counts = {}
    for r in RECORDS:
        if r["dravya"] != name and r.get("sanskrit") in mine:
            counts[r["dravya"]] = counts.get(r["dravya"], 0) + 1
    return sorted(counts, key=counts.get, reverse=True)[:4]


SKELETON = (
    "<div class='loading'><div class='spinner'>🌿</div><p>Tracing the Granthas...</p>"
    "<div class='bone'></div><div class='bone short'></div><div class='bone'></div></div>"
)


def show_loading():
    return gr.update(visible=False), gr.update(visible=True), SKELETON, "", "", ""


def respond(query, last):
    time.sleep(0.7)  # lets the loading animation show
    query = (query or "").strip()
    matches = search(query)
    note = ""
    if not matches and last and topics_in(query):
        matches = search(last)
        query = f"{query} {last}"
        note = f"*Follow-up about **{safe(last)}**.*\n\n"
    names = names_in(matches)
    buttons = [gr.update(visible=False)] * 4
    if not names:
        message = ask(query) if query else "Type a herb name or a question to begin."
        card = f"<div class='profile'><h2>No evidence found</h2><p>This pilot collection covers five herbs so far.</p></div>"
        return [card, "", "", message, *buttons, last]
    profiles = "".join(profile_html(n) for n in names)
    references = "".join(passages_html([r for r in matches if r["dravya"] == n]) for n in names)
    table = compare_names(names) if len(names) > 1 else comparison(matches)
    asked = "?" in query or len(normalise(query).split()) > 2
    answer = note + ask(query) if asked and len(names) == 1 else note
    related = related_to(names[0])
    buttons = [
        gr.update(value=related[i], visible=True) if i < len(related) else gr.update(visible=False)
        for i in range(4)
    ]
    return [profiles, references, table, answer, *buttons, names[0]]


def go_home():
    return gr.update(visible=True), gr.update(visible=False), "", ""


def svg_uri(top, middle, bottom, sun, x):
    art = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1200 700' preserveAspectRatio='xMidYMid slice'>"
        f"<defs><linearGradient id='s' x1='0' y1='0' x2='0' y2='1'><stop offset='0' stop-color='{top}'/>"
        f"<stop offset='1' stop-color='{middle}'/></linearGradient></defs>"
        "<rect width='1200' height='700' fill='url(#s)'/>"
        f"<circle cx='{x}' cy='330' r='90' fill='{sun}' opacity='0.6'/>"
        f"<path d='M0 480 Q220 340 460 470 T900 440 T1200 470 V700 H0Z' fill='{bottom}' opacity='0.75'/>"
        f"<path d='M0 580 Q300 470 620 570 T1200 545 V700 H0Z' fill='{bottom}'/>"
        "<g fill='#7fae7a' opacity='0.35'><path d='M80 700C40 560 130 480 250 460C260 580 190 670 80 700Z'/>"
        "<path d='M1130 700C1180 540 1080 470 960 450C945 580 1020 670 1130 700Z'/></g></svg>"
    )
    return 'url("data:image/svg+xml,' + quote(art) + '")'


SCENES = [
    svg_uri("#071d14", "#2a6a48", "#0c2a1c", "#f4c76a", 880),
    svg_uri("#14213a", "#b9774a", "#12291f", "#ffe3a3", 300),
    svg_uri("#0b2b2b", "#7ea583", "#123524", "#fff4d6", 620),
]


def logo_html(path, css_class):
    """The logo image, or a leaf if the file is missing."""
    if not os.path.exists(path):
        return f"<span class='{css_class}'>🌿</span>"
    with open(path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return (
        f"<span class='{css_class}'><img src='data:image/jpeg;base64,{data}' "
        "alt='AyurAI: Trace the Granthas'></span>"
    )


CSS = """
.gradio-container {max-width: 1120px !important; margin: auto !important;}
#nav {display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px;}
#nav a {margin: 0 10px; text-decoration: none; color: #1f5d3a; font-weight: 600;}
#nav .brand {display: flex; align-items: center; gap: 10px; font-weight: 800; font-size: 1.3rem;}
#nav .start {background: #1f5d3a; color: #fff; padding: 8px 18px; border-radius: 999px;}
.mark {display: inline-block; border-radius: 14px; overflow: hidden; line-height: 0;
  animation: breathe 3s ease-in-out infinite, halo 3s ease-in-out infinite;}
.mark img {height: 54px; width: auto;}
.herologo {display: inline-block; position: relative; overflow: hidden; line-height: 0; width: 72%;
  max-width: 340px; margin: 0 auto 22px; padding: 10px; border-radius: 36px; background: #fbf0dd;
  border: 1px solid #e8c57a; box-shadow: 0 0 0 7px #ffffff14, 0 0 0 8px #e8c57a66, 0 24px 60px #0008;}
.herologo img {width: 100%; height: auto; border-radius: 28px;}
.herologo::after {content: ''; position: absolute; top: 0; bottom: 0; width: 30%; left: -50%;
  transform: skewX(-20deg); background: linear-gradient(90deg, transparent, #ffffff66, transparent);
  animation: shine 6s ease-in-out infinite;}
@keyframes halo {50% {box-shadow: 0 0 34px 6px #d9a44199;}}
@keyframes shine {60%, 100% {left: 130%;}}
#stage {min-height: 76vh; justify-content: center; align-items: center; text-align: center;
  padding: 44px 18px; border-radius: 28px; gap: 16px; background-size: cover;
  background-position: center; background-image: SCENE0; animation: scenes 18s ease-in-out infinite;}
@keyframes scenes {0%, 27% {background-image: SCENE0;} 33%, 60% {background-image: SCENE1;}
  66%, 94% {background-image: SCENE2;} 100% {background-image: SCENE0;}}
#stage .block, #stage .form, #stage .row {background: transparent !important; border: none !important;
  box-shadow: none !important;}
#hero .badge {display: inline-block; color: #fff; background: #ffffff1f; border: 1px solid #ffffff66;
  border-radius: 999px; padding: 6px 16px; backdrop-filter: blur(8px); animation: rise .8s both;}
#hero h1 {color: #fff !important; font-size: clamp(2rem, 5vw, 3.4rem); line-height: 1.12; margin: 18px 0 10px;
  animation: rise 1s .1s both;}
#hero p {color: #fdf6e3 !important; font-size: 1.1rem; animation: rise 1s .25s both;}
#hero .float {position: absolute; font-size: 1.8rem; opacity: .75; animation: float 7s ease-in-out infinite;}
#stage #searchbar {max-width: 760px; width: 100%; margin: 0 auto !important; flex-wrap: nowrap !important;
  align-items: center; padding: 10px; gap: 8px; border-radius: 999px; background: #fffdf6 !important;
  box-shadow: 0 16px 50px #0007 !important; transition: transform .25s, box-shadow .25s;}
#stage #searchbar:focus-within {transform: scale(1.02); box-shadow: 0 0 0 4px #d9a441aa, 0 20px 60px #0008 !important;}
#searchbar textarea, #searchbar input {background: transparent !important; color: #1d2b22 !important;
  border: none !important; box-shadow: none !important; font-size: 1.05rem;}
#go, #clear {min-width: 48px !important; max-width: 52px; height: 46px; border-radius: 999px !important;}
#go {background: #1f6b43 !important; color: #fff !important;}
#clear {background: #eef3ea !important; color: #1d2b22 !important;}
#popular p {color: #fff !important; margin: 0;}
#chips {justify-content: center; flex-wrap: wrap; max-width: 760px; margin: 0 auto !important; gap: 8px;}
#chips button {flex: 0 0 auto !important; min-width: 0 !important; border-radius: 999px !important;
  background: #ffffff22 !important; color: #fff !important; border: 1px solid #ffffff88 !important;
  backdrop-filter: blur(8px); transition: transform .2s, background .2s;}
#chips button:hover {transform: translateY(-3px); background: #ffffff44 !important;}
.section {margin: 38px 0 6px; text-align: center; animation: rise .8s both;}
.grid {display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px;}
.step {background: #fffaf0; color: #25332a; border: 1px solid #dfe8d8; border-radius: 22px; padding: 20px;
  text-align: left; transition: transform .25s, box-shadow .25s;}
.step * {color: #25332a !important;}
.step:hover {transform: translateY(-6px); box-shadow: 0 14px 30px #1f5d3a22;}
#cards button {min-height: 110px; border-radius: 22px !important; font-size: 1.1rem; white-space: pre-line;
  background: linear-gradient(145deg, #fffaf0, #e3eedc) !important; color: #1f5d3a !important;
  transition: transform .25s;}
#cards button:hover {transform: translateY(-6px) rotate(-1deg);}
.cta {background: linear-gradient(120deg, #123c28, #2f7d4f, #8a6a24); background-size: 200% 200%;
  animation: drift 9s ease infinite; border-radius: 26px; padding: 34px 18px; text-align: center;}
.cta * {color: #fff !important;}
.cta a {display: inline-block; background: #fff3d1; color: #123c28 !important; padding: 10px 24px;
  border-radius: 999px; text-decoration: none; font-weight: 700;}
#footer {margin-top: 34px; border-top: 1px solid #cfe3d4; padding-top: 18px; text-align: center;}
#footer details {display: inline-block; margin: 0 8px; vertical-align: top; max-width: 320px;}
.devs span {display: inline-block; margin: 6px; padding: 6px 16px; border-radius: 999px;
  background: #1f5d3a; color: #fff !important;}
.profile {background: #fffaf0; border-radius: 22px; padding: 18px 22px; margin-bottom: 14px;
  border: 1px solid #dfe8d8; animation: rise .6s both;}
.profile, .profile * {color: #25332a !important;}
.profile h2 span {font-weight: 400; opacity: .7;}
.pills {display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px;}
.pill {background: #e8f1e2; border-radius: 16px; padding: 10px 14px;}
.pill small {display: block; opacity: .7;}
.loading {text-align: center; padding: 20px;}
.spinner {font-size: 2.6rem; display: inline-block; animation: spin 1s linear infinite;}
.bone {height: 70px; border-radius: 18px; margin: 12px 0;
  background: linear-gradient(90deg, #e6eee2 25%, #f8f4e6 50%, #e6eee2 75%); background-size: 200% 100%;
  animation: shimmer 1.2s linear infinite;}
.bone.short {height: 34px; width: 60%;}
.passage {border: 1px solid #cfe3d4; border-left: 5px solid #2f7d4f; border-radius: 16px;
  padding: 6px 16px; margin-bottom: 12px; animation: rise .6s both;}
.passage:nth-of-type(2) {animation-delay: .1s;} .passage:nth-of-type(3) {animation-delay: .2s;}
.tiles {display: grid; grid-template-columns: repeat(auto-fill, minmax(140px, 1fr)); gap: 10px;}
.tile {aspect-ratio: 1 / 1; display: flex; flex-direction: column; justify-content: center; align-items: center;
  gap: 6px; text-align: center; padding: 8px; cursor: pointer; background: #f1f8f2; color: #1f5d3a;
  border: 2px solid #2f7d4f; border-radius: 20px; transition: transform .2s, box-shadow .2s;}
.tile:hover {transform: translateY(-5px); box-shadow: 0 12px 24px #1f5d3a33;}
.tile span {font-size: .8rem;} .tile::after {content: 'View Reference'; font-size: .75rem; text-decoration: underline;}
.popup {width: min(640px, 92vw); max-height: 80vh; overflow: auto; margin: auto; padding: 16px 22px;
  background: #ffffff; color: #1d2b22; border: 3px solid #2f7d4f; border-radius: 18px;}
.popup:popover-open {animation: rise .3s both;}
.popup * {color: #1d2b22 !important;}
.popup::backdrop {background: rgba(0, 0, 0, .55);}
.popup .close {float: right; cursor: pointer; border: 1px solid #2f7d4f; border-radius: 8px;
  padding: 4px 10px; background: #f1f8f2;}
@keyframes spin {to {transform: rotate(360deg);}}
@keyframes breathe {50% {transform: scale(1.09);}}
@keyframes rise {from {opacity: 0; transform: translateY(18px);} to {opacity: 1; transform: none;}}
@keyframes float {50% {transform: translateY(-22px) rotate(14deg);}}
@keyframes shimmer {to {background-position: -200% 0;}}
@keyframes drift {50% {background-position: 100% 50%;}}
@media (max-width: 640px) {#nav .links {display: none;} #hero .float {display: none;}
  #stage {min-height: 70vh; padding: 28px 10px;} #stage #searchbar {border-radius: 22px;}}
@media (prefers-reduced-motion: reduce) {* {animation: none !important; transition: none !important;}}
"""
for number, scene in enumerate(SCENES):
    CSS = CSS.replace(f"SCENE{number}", scene)

THEME = gr.themes.Soft(primary_hue="green", secondary_hue="orange")
status = "AyurParam: loaded" if model is not None else "AyurParam: NOT loaded"

NAV = (
    f"<div id='nav'><div class='brand'>{logo_html('logo_mark.jpg', 'mark')} AyurAI "
    "<small>Trace the Granthas</small></div>"
    "<div class='links'><a href='#stage'>Home</a><a href='#explore'>Explore Ayurveda</a>"
    "<a href='#footer'>About</a></div><a class='start' href='#stage'>Get Started</a></div>"
)
HERO = (
    "<div id='hero'><span class='float' style='left:4%;top:8%'>🍃</span>"
    "<span class='float' style='right:6%;top:18%;animation-delay:2s'>🌿</span>"
    "<span class='float' style='left:9%;top:70%;animation-delay:4s'>✨</span>"
    f"{logo_html('logo.jpg', 'herologo')}<br>"
    "<span class='badge'>✨ AI-Powered Ayurvedic Knowledge Discovery</span>"
    "<h1>Search Ayurveda.<br>Trace Every Source.</h1>"
    "<p>Herbs and their classical references today. Conditions, formulations and research next.</p></div>"
)
SECTIONS = (
    "<div class='section'><h2>How AyurAI works</h2></div><div class='grid'>"
    "<div class='step'><h3>01 · Search or ask</h3><p>Type a herb name or a question about it.</p></div>"
    "<div class='step'><h3>02 · Discover its information</h3><p>Explore its properties and details.</p></div>"
    "<div class='step'><h3>03 · Trace the Granthas</h3><p>Open classical references and their sources.</p></div></div>"
    "<div class='section'><h2>Why AyurAI?</h2></div><div class='grid'>"
    "<div class='step'>🔎 AI-assisted knowledge discovery</div><div class='step'>📜 Classical reference exploration</div>"
    "<div class='step'>⏱️ Built to speed up reference search</div><div class='step'>🌿 Simple Hindi and English notes</div>"
    "<div class='step'>🔗 Every entry shows its source and check status</div></div>"
    "<div class='cta'><h2>Every Answer Has Roots. Trace Them.</h2>"
    "<p>Begin your journey into classical Ayurvedic knowledge.</p><a href='#explore'>Explore Ayurveda</a></div>"
)
FOOTER = (
    "<div id='footer'><h3>AyurAI · Trace the Granthas</h3>"
    "<p><a href='#stage'>Home</a> · <a href='#explore'>Explore Ayurveda</a></p>"
    "<details><summary>About</summary><p>A student prototype that searches a small collection of classical "
    "Ayurveda passages. Entries await expert verification.</p></details>"
    "<details><summary>Contact</summary><p>Shree Lal Bahadur Shastri Ayurvedic Mahavidyalaya, Handia, "
    "Prayagraj</p></details>"
    "<details><summary>Privacy</summary><p>No account is needed. Questions are processed by the running "
    "prototype and its hosting services. Do not type personal or health details.</p></details>"
    f"<details><summary>Disclaimer</summary><p>{DISCLAIMER}</p></details>"
    "<p>Developed by</p><div class='devs'><span>Ashish Tiwari</span><span>Prateek Mishra</span>"
    f"<span>Abhinav Mishra</span></div><p><small>{status}</small></p></div>"
)

with gr.Blocks(title="AyurAI - Trace the Granthas") as demo:
    last = gr.State("")
    gr.HTML(NAV)
    with gr.Column(elem_id="stage"):
        gr.HTML(HERO)
        with gr.Row(elem_id="searchbar"):
            query = gr.Textbox(
                show_label=False,
                container=False,
                scale=8,
                placeholder="Search Ayurveda: a herb, a reference or a question…",
            )
            clear = gr.Button("✕", elem_id="clear", scale=1)
            go = gr.Button("➤", elem_id="go", scale=1)
        gr.HTML("<div id='popular'><p>Explore popular searches</p></div>")
        with gr.Row(elem_id="chips"):
            popular = ["Ashwagandha", "Guduchi", "Haritaki", "Amalaki", "Shatavari", "Yashtimadhu"]
            labels = [n if n in IDENTITY else f"{n} · soon" for n in popular]
            chips = [gr.Button(label, size="sm") for label in labels]

    with gr.Column(visible=False, elem_id="results") as results:
        new_search = gr.Button("← New search", size="sm")
        info = gr.HTML()
        answer = gr.Markdown()
        with gr.Tab("📜 Classical references"):
            references = gr.HTML()
        with gr.Tab("⚖️ Compare"):
            table = gr.Markdown()
        gr.Markdown("### Related herbs")
        with gr.Row():
            related_buttons = [gr.Button(visible=False) for _ in range(4)]
        gr.HTML(f"<p><small>{DISCLAIMER}</small></p>")

    with gr.Column() as home:
        gr.HTML("<div class='section' id='explore'><h2>Discover Ayurveda</h2></div>")
        with gr.Row(elem_id="cards"):
            cards = [
                gr.Button(f"{name}\n{IDENTITY[name][0]}") if name in IDENTITY
                else gr.Button(f"{name}\ncoming soon", interactive=False)
                for name in popular
            ]
        gr.HTML(SECTIONS)
    gr.HTML(FOOTER)

    loading_outputs = [home, results, info, references, table, answer]
    answer_outputs = [info, references, table, answer, *related_buttons, last]

    SCROLL = (
        "() => setTimeout(() => document.getElementById('results')"
        "?.scrollIntoView({behavior: 'smooth'}), 200)"
    )

    def finish(step):
        """Show the loading animation, scroll to it, then fill in the results."""
        shown = step(show_loading, None, loading_outputs)
        shown.then(None, None, None, js=SCROLL)
        shown.then(respond, [query, last], answer_outputs)

    finish(go.click)
    finish(query.submit)
    for button, name in list(zip(chips, popular)) + list(zip(cards, popular)):
        finish(button.click(lambda n=name: n, None, query).then)
    for button in related_buttons:
        finish(button.click(lambda value: value, button, query).then)
    clear.click(lambda: "", None, query)
    new_search.click(go_home, None, [home, results, query, last])

# In Google Colab, create a temporary public link.
demo.launch(
    share=True if "COLAB_RELEASE_TAG" in os.environ else None,
    theme=THEME,
    css=CSS,
)
