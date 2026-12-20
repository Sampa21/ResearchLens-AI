from pathlib import Path
from html import escape
import re
import json
import pandas as pd
import streamlit as st
from document_processor import process
from retrieval import encoder, build
from requests_plan import suggestions, decompose
from llm import MODELS, installed
from workflow import run, FAST, CHECK
import os
from evaluation_ui import dashboard, stamp, remember, workspace_history, short_name

st.set_page_config(page_title="ResearchLens AI", page_icon="🔎", layout="wide")
st.markdown("""<style>
.block-container{max-width:1080px;padding-top:4.25rem;padding-bottom:4rem}
h1,h2,h3{letter-spacing:-.035em}
[data-testid="stSidebar"]{border-right:1px solid #d8e4e6}
[data-testid="stSidebar"] [data-testid="stSidebarContent"]{padding-top:0}
[data-testid="stMetric"]{border:1px solid #cbdedc;border-radius:14px;padding:14px}
.brand{font-weight:750;font-size:1.42rem;letter-spacing:-.04em;margin-bottom:22px}
.brand span{background:#086858;color:white;padding:6px 9px;border-radius:11px;margin-right:9px}
.banner{background:linear-gradient(112deg,#102c40,#12585a);color:white;padding:20px 26px;
border-radius:19px;margin:0 0 20px;position:relative;overflow:hidden}
.banner:after{content:"";position:absolute;top:-65px;right:-55px;height:245px;width:245px;border-radius:50%;
border:1px solid #8ddccc44;box-shadow:0 0 0 25px #8ddccc12,0 0 0 52px #8ddccc10,0 0 0 81px #8ddccc0b}
.banner h1{color:white;font-size:1.95rem;padding:4px 0 7px}
.banner small{font-size:.7rem;letter-spacing:.16em;color:#9aebd4;font-weight:700}
.banner div{color:#e0eff0;font-size:.97rem}
.paper{border-radius:10px;padding:10px 14px;background:#e9f6f1;color:#11564d;
border-left:4px solid #158671;overflow-wrap:anywhere;margin:3px 0 6px}
.answer{line-height:1.75;font-size:1.06rem;white-space:pre-wrap;overflow-wrap:anywhere}
.answer b{color:#007564;background:#e3f4ec;border-radius:4px;padding:1px 4px}
.stButton button{border-radius:10px}
[data-testid="stSidebar"] [role="radiogroup"] label{padding:5px 0}
[data-testid="stSidebar"] hr{margin:4px 0}
[data-testid="stVerticalBlockBorderWrapper"]{border-radius:16px}
[data-testid="stExpander"] summary{font-weight:550}
[data-testid="stFileUploaderDropzone"]{border:1px dashed #72a79e;background:#f4faf8}
[data-testid="stSidebar"] label p{font-size:.96rem}
.brand{margin-bottom:12px}
[data-testid="stMain"] [data-testid="stText"] pre{font-family:inherit;font-size:1rem;line-height:1.62;white-space:pre-wrap;overflow-wrap:anywhere}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked){color:#076355;font-weight:650}
[data-testid="stMetric"]{min-width:0;padding:10px}
[data-testid="stMetricValue"]{font-size:1.45rem}
.compare{overflow-x:auto}
.compare table{width:100%;border-collapse:collapse}
.compare td,.compare th{vertical-align:top;line-height:1.55;min-width:230px;white-space:pre-wrap;overflow-wrap:anywhere;padding:12px;border:1px solid #dce7e7}
.compare th{background:#eaf5f2;text-align:left;color:#11564d}
.compare th:first-child{min-width:115px}
@media(max-width:650px){.block-container{padding:4rem 1rem}.banner{padding:16px}.banner h1{font-size:1.55rem}}
</style>""", unsafe_allow_html=True)
s = st.session_state
for key, default in dict(history=[], records=[], manual={}, papers={}, samples={}, active="papers",
                         scope=[], version=0, notice="", issues=[], upload_id=0).items():
    s.setdefault(key, default)
import document_store as store


@st.cache_resource(show_spinner=False)
def embedder():
    return encoder()


def activate(group, names):
    s.active = group
    s.scope = list(names)
    s.version += 1
    s.upload_id += 1
    st.rerun()


s.setdefault("demo",{})
s.setdefault("loaded_ids",{})
s.setdefault("failed",{})
collections = {"papers":"My papers","samples":"Synthetic examples","demo":"Demo PDFs"}
metadata = {d["name"]:d for d in store.catalog()}
for name,uid in list(s.loaded_ids.items()):
    if metadata.get(name,{}).get("id")!=uid:
        s.papers.pop(name,None)
        del s.loaded_ids[name]
        s.history = [r for r in s.history if name not in r["scope"]]
        keep = [i for i,r in enumerate(s.records) if name not in r["scope"]]
        labels = {k:v for k,v in s.manual.items() if k[0]!="This session"}
        for new,old in enumerate(keep):
            key = ("This session",old)
            if key in s.manual:
                labels["This session",new] = s.manual[key]
        s.manual = labels
        s.records = [s.records[i] for i in keep]
        s.version += 1
for name,d in metadata.items():
    uid = d["id"]
    if name not in s.papers and uid not in s.failed and uid not in s.get("unloaded",set()):
        try:
            with st.spinner("Restoring "+name):
                s.papers[name] = store.restore(uid,embedder)
                s.loaded_ids[name] = uid
        except Exception as exc:
            s.failed[uid] = str(exc)
s.library = s[s.active]
s.scope = [n for n in s.scope if n in s.library]
if "first_load" not in s:
    s.first_load = False
    s.history = workspace_history(visible=True)
    s.scope = list(s.papers)


def add_files(files, selected=None):
    added = []
    s.issues = []
    with st.spinner("Reading and indexing your documents…"):
        for name,data in files:
            try:
                if selected:
                    s.demo[name] = build(embedder(),process(name,data))
                else:
                    s.loaded_ids[name],s.papers[name] = store.save(name,data,embedder)
                added.append(name)
            except Exception as exc:
                s.issues.append(f"{name} · {exc}")
    if added:
        s.notice = f"{len(added)} added and selected."
        activate("demo" if selected else "papers", selected if selected and not s.issues else added)
    s.upload_id += 1
    st.rerun()


LABELS = {FAST:"Quick Answer", CHECK:"Verified Answer"}
PAGES = {"Research Assistant":"Research Workspace", "Document Library":"Document Library",
         "Evaluation Dashboard":"Evaluation Dashboard", "About and Architecture":"About & Settings"}
s.setdefault("settings", dict(model=MODELS[0], light=False, k=3, context=2048))


def settings():
    cfg = s.settings
    light = st.toggle("Lightweight mode", value=cfg["light"], key="low_memory",
                      help="Uses 1.5B and two passages initially. The model must be installed in Ollama.")
    if cfg["light"] != light:
        cfg.update(model=MODELS[int(light)],light=light,k=2 if light else 3)
    cfg["model"] = st.selectbox("Local model",MODELS,index=MODELS.index(cfg["model"]),key=f"model{light}")
    cfg["k"] = st.slider("Passages",1,6,cfg["k"],key=f"passages{light}",
                         help="More passages add context and can introduce distractions. Comparisons include every selected paper.")
    cfg["context"] = st.select_slider("Context tokens",[2048,3072,4096],value=cfg["context"],
                                    help="Prompt and response budget. Larger settings can increase memory and latency.")
    st.caption("Settings apply to the next question. Summaries scan all sections and show the overview and optional section evidence.")


with st.sidebar:
    st.markdown('<div class="brand"><span>R</span>ResearchLens AI</div>',unsafe_allow_html=True)
    page = st.radio("Navigate", list(PAGES), format_func=PAGES.get, key="nav", label_visibility="collapsed")
    st.divider()
    mode = st.radio("Answer style", [FAST,CHECK], format_func=LABELS.get, key="answer_style",
                    captions=["Checks claims against citations.", "Adds a review and may revise once. Takes longer."])
    st.caption("Both modes can make mistakes. Check the cited passages.")
    with st.expander("Advanced Settings"):
        settings()
    model, k, context = (s.settings[key] for key in ("model","k","context"))
    available = installed()
    st.divider()
    if available is None:
        st.error("Start Ollama, then refresh the connection.")
    elif model not in available:
        st.warning(f"Select an model in Advanced Settings or run ollama pull {model}.")
    else:
        st.badge("Local model ready",color="green")
    st.caption(f"{len(s.library)} documents · " + collections[s.active])
    if not available or model not in available or page=="Evaluation Dashboard":
        st.button("Refresh connection",icon=":material/refresh:")

def library_link():
    st.button("Open Document Library", on_click=lambda: s.update(nav="Document Library"))


def upload():
    files = st.file_uploader("PDF or UTF-8 TXT · indexing starts automatically",
                             ["pdf", "txt"], accept_multiple_files=True, key=f"files{s.upload_id}")
    if files:
        st.info("Indexing pending. Wait for your selected papers to appear.")
        add_files([(f.name, f.getvalue()) for f in files])
    st.caption("Uploads are saved on this computer.")
def library_switch():
    if s.active != "papers":
        st.info(collections[s.active]+" only. Personal uploads are separate.")
        if st.button("Return to my papers"):
            activate("papers", s.papers)
    elif s.samples and st.button("Switch to synthetic examples"):
        activate("samples", s.samples)
    if s.notice:
        st.success(s.notice)
        s.notice = ""
    for issue in s.issues:
        st.error(issue)
    s.issues = []


def prose(text):
    safe = re.sub(r"(\[\d+\])",r"<b>\1</b>",escape(text))
    st.markdown(f'<div class="answer">{safe}</div>',unsafe_allow_html=True)


def show(result, technical=False):
    accepted = result["outcome"]=="accepted"
    name = LABELS.get(result["mode"],result["mode"])
    st.caption(f"{name}  ·  {result['seconds']:.2f} s" + (f"  ·  {result['model']}  ·  {result['revisions']} revisions" if technical else ""))
    if result.get("parts"):
        st.caption(result["reason"].removesuffix(" 0 processing errors."))
        if result["outcome"]=="partial":
            st.warning("Partial answer. Only the supported parts are shown as answers.")
        if result["comparison"]:
            rows = {}
            for part in result["parts"]:
                rows.setdefault(part["label"],{})[part["paper"]] = part["answer"]
            frame = pd.DataFrame.from_dict(rows,orient="index")
            frame.columns = [short_name(n) for n in frame.columns]
            frame.insert(0,"Criterion",frame.index)
            st.html('<div class="compare">'+frame.to_html(index=False,escape=True,border=0)+'</div>')
            if result["contrasts"]:
                st.markdown("**Similarities and differences in the cited evidence**")
                for note in result["contrasts"]:
                    if "· Paper-specific evidence" not in note:
                        st.text(note)
            st.caption("Shared terms describe the excerpts only. Missing text does not establish a difference between studies.")
        else:
            for i,part in enumerate(result["parts"],1):
                st.divider()
                st.text(f"{i}. {part['label']}")
                if part["ok"]:
                    prose(part["answer"])
                else:
                    st.warning(part["answer"]+". Try a narrower question or check the selected paper.")
        if technical:
            for i,part in enumerate(result["parts"],1):
                with st.expander(f"Part {i} · {part['paper'] or part['label']}"):
                    st.caption("Local references below apply to this part only.")
                    show(part["trace"],technical=True)
    elif accepted and result.get("depth")=="Insights":
        st.subheader("Evidence from the paper")
        st.caption("Exact excerpts. Any claim of novelty reflects the authors' perspective.")
        for row in result["summary"]:
            st.markdown(f"**{row['topic']}**")
            ref = row["ref"]
            if ref:
                page = result["evidence"][ref-1]["page"]
                prose(row["text"] + f" [{ref}]" + (f" (p. {page})" if page else ""))
            else:
                st.caption(row["text"])
        st.subheader("AI-suggested questions")
        st.caption("References show what inspired each idea. Check the broader literature before treating a gap as established.")
        for label in ("Possible research gap","Future research direction"):
            st.markdown(f"**{label}**")
            idea = next((i for i in result["ideas"] if i["label"]==label),None)
            if idea:
                st.text(f"{idea['text']} [{idea['ref']}]" + (f" (p. {idea['page']})" if idea["page"] else ""))
            else:
                st.caption("No grounded suggestion available. Inspect the cited passages for context.")
    elif accepted and (result.get("summary") or result.get("narrative")):
        if result.get("narrative"):
            st.caption("Overview from source sentences" if result.get("overview_extract") else "Cited overview")
            prose(result["narrative"])
        if result["summary"]:
            st.subheader("Study details")
        missing = []
        for row in result["summary"]:
            if row["ref"]:
                with st.container(border=True):
                    st.markdown(f"**{row['topic']}**")
                    prose(row["text"]+f" [{row['ref']}]")
            else:
                missing.append(row["topic"])
        if missing:
            st.caption("No clear passage found for " + ", ".join(missing).lower()+".")
    elif result.get("facts"):
        st.caption("Exact source sentences. Use the source badges to check context. Brackets inside quotations belong to the paper.")
        for fact in result["facts"]:
            st.badge(f"Source {fact['supported_by'][0]} · {fact['source']}")
            st.text(fact["claim"])
    elif accepted and result.get("evidence") and result["evidence"][0].get("criterion") and not result["revisions"]:
        st.caption("Exact source excerpts · check the page references below")
        for item in result["evidence"]:
            st.text(f"{item['criterion']} · {item['source']} [{item['ref']}]")
            st.text(item["text"])
    elif accepted:
        if result.get("attempts") and result["attempts"][-1].get("direct_extract"):
            st.caption("Source wording · check the cited fact in context.")
        if result.get("attempts") and result["attempts"][-1].get("used_excerpts"):
            st.warning("Source excerpt included because a paraphrase failed verification. Check that it answers your question.")
        lines = []
        for sentence in re.split(r"(?<=[.!?])\s+(?=[A-Z])",result["answer"]):
            refs = dict.fromkeys(re.findall(r"\[\d+\]",sentence))
            body = re.sub(r"\s*\[\d+\]","",sentence).strip()
            lines.append(escape(body)+" "+" ".join(f"<b>{r}</b>" for r in refs))
        st.markdown('<div class="answer">'+"\n\n".join(lines)+'</div>',unsafe_allow_html=True)
    elif result["outcome"]=="error":
        st.error("The local model or claim checker could not complete this request. Check Ollama and setup, then retry.")
    else:
        st.warning("I couldn’t verify an answer.")
        if len(result["scope"]) > 1:
            st.info("Check the passages for each paper below. Try asking the same question separately for each paper.")
        elif result.get("summary_stats"):
            st.info("The selected excerpts did not pass the summary checks. Ask about one section, such as the main findings.")
        elif not result.get("attempts"):
            st.info("Search found too little relevant text. Check the selected PDF and try a distinctive phrase from its abstract.")
        elif result.get("reviews"):
            st.info("The automated review rejected the response. Check the passages below for missing details or narrow your question.")
        else:
            st.info("The answer could not be linked reliably to the passages. Try one fact at a time using the paper’s terminology.")
    if (not technical and result.get("evidence") and len(result["scope"]) > 1
            and result["question"].startswith("Compare the selected research.")):
        with st.expander("Read papers side by side", expanded=not accepted):
            st.caption("Retrieved passages for your review. A match can miss the relevant finding.")
            for offset in range(0, len(result["scope"]), 2):
                pair = result["scope"][offset:offset+2]
                for col, paper in zip(st.columns(len(pair)), pair):
                    with col:
                        st.text(paper)
                        matches = [e for e in result["evidence"] if e["source"] == paper]
                        if not matches:
                            st.caption("No passage available")
                        for match in matches:
                            st.caption(f"Source {match['ref']}" + (f" · page {match['page']}" if match["page"] else ""))
                            st.text(match.get("original", match["text"]))
    if result.get("evidence"):
        st.markdown("**Supporting passages**" if accepted else "**Passages searched**")
        cited = {n for c in result.get("claims",[]) for n in c.get("supported_by",[])}
        if cited:
            st.caption("Cited passages appear first. Open a number to read the original context.")
        for e in sorted(result["evidence"],key=lambda e:e["ref"] not in cited):
            label = f"[{e['ref']}]  {short_name(e['source'])}" + (f"  ·  page {e['page']}" if e["page"] else "")
            if cited and e["ref"] not in cited:
                label += " · Additional context"
            if technical and e.get("similarity") is not None:
                label += f"  ·  {e['chunk']}  ·  cosine {e['similarity']:.3f}"
            with st.expander(label):
                if len(e["source"])>45:
                    st.text(e["source"])
                if e.get("section"):
                    st.text(e["section"])
                st.text(e.get("original",e["text"]))
                if technical and e.get("original",e["text"])!=e["text"]:
                    st.caption("Excerpt used for verification")
                    st.text(e["text"])
    if not technical:
        return
    st.text(result["outcome"].upper()+" · "+result["reason"])
    st.caption("Cosine measures search similarity. NLI tests entailment per cited passage. Neither is a probability that the answer is correct.")
    if result.get("summary_stats"):
        st.json(result["summary_stats"])
    for i,attempt in enumerate(result.get("attempts", []),1):
        with st.expander(f"Draft {i} · claim checks",expanded=i==len(result["attempts"])):
            st.text(attempt["answer"])
            if attempt.get("question_fit"):
                st.caption("Question check · "+attempt["question_fit"]+". This check can miss incomplete answers.")
            for row in attempt["claims"]:
                st.text(row["claim"])
                if row.get("replacement"):
                    st.caption("Proposed source replacement")
                    st.json(row["replacement"])
                st.dataframe(pd.DataFrame(row["checks"]),hide_index=True)
            if attempt.get("feedback"):
                st.text(attempt["feedback"])
            st.json(attempt["evidence"],expanded=False)
    for i,r in enumerate(result["reviews"],1):
        with st.expander(f"Review {i} · Support {r['groundedness']}/5 · Relevance {r['relevance']}/5 · Completeness {r['completeness']}/5"):
            st.text(r["feedback"])
            if r.get("candidate"):
                st.text(r["candidate"])
    for event in result.get("searches",[]):
        with st.expander("Retrieval · "+event["stage"]):
            st.json(event)

def assistant():
    st.markdown("""<div class="banner"><small>RESEARCHLENS &nbsp; / &nbsp; PRIVATE SESSION</small>
    <h1>Research Workspace</h1><div>Explore papers privately. Ask a question, build a summary or compare studies.</div></div>""",
                unsafe_allow_html=True)
    library_switch()
    if os.environ.get("RESEARCHLENS_TEST_FIXTURES")=="1":
        from evaluate import library_from_samples
        if st.button("Load synthetic samples"):
            s.samples = library_from_samples(embedder())
            activate("samples",s.samples)
    if not s.library:
        library_link()
        for col, num, title, description in zip(st.columns(3), ["01", "02", "03"],
                  ["Add papers", "Choose a task", "Check the evidence"],
                  ["Upload PDFs with selectable text or UTF-8 text files.", "Ask a focused question, summarise one paper or compare up to four.", "Open the numbered passages to see what supports each answer."]):
            with col.container(border=True):
                st.caption(num)
                st.markdown(f"**{title}**")
                st.caption(description)
        return
    with st.container(border=True):
        labels = {"Ask":"Ask AI","Summarise":"Summarise","Compare":"Compare Papers","Research Insights":"Research Insights"}
        action = st.segmented_control("Research task",list(labels),default="Ask",format_func=labels.get,
                                      selection_mode="single",width="stretch",key=f"action{s.version}") or "Ask"
        task = action
        if action=="Ask":
            task = st.selectbox("Question type",["Ask","Explain methodology","Identify findings","Identify limitations"],
                                format_func=lambda x:"Your own question" if x=="Ask" else x,
                                key=f"intent{s.version}")
        compare = action=="Compare"
        depth = st.radio("Summary depth",["Concise","Detailed"],horizontal=True) if task=="Summarise" else (
            "Insights" if task=="Research Insights" else None)
        hints = {"Research Insights":"Choose one paper to explore its contributions, evidence, limitations and possible next studies.","Ask":"Choose the sources to search. Ask a follow-up with the same papers selected.",
                 "Summarise":"Choose one paper. Get a cited overview. Detailed adds evidence by section, including architecture and experiments where available.",
                 "Compare":"Choose two to four papers. Each contributes evidence to the comparison."}
        st.caption(hints[action])
        if task == "Ask" or compare:
            defaults = s.scope[:4] if compare else s.scope
            if compare and len(defaults) < 2:
                defaults = list(s.library)[:4]
            names = st.multiselect("Active papers", list(s.library), default=defaults,
                                   max_selections=4 if compare else None, key=f"scope_{s.version}_{task}")
        else:
            names = [st.selectbox("Active paper", list(s.library),
                                  index=list(s.library).index(s.scope[0]) if s.scope else 0,
                                  key=f"single_{s.version}")]
        s.scope = names
        if names:
            st.caption(f"Searching {len(names)} selected document{'s' if len(names)!=1 else ''}.")
        if not names or (compare and len(names)<2):
            st.warning("Select two to four papers for comparison." if compare else "Select at least one paper.")
        key = f"q_{s.version}_{task}"
        if action=="Ask" and task=="Ask":
            prompts = list(dict.fromkeys(example for _,example in suggestions(s.library,names)))[:3]
            if prompts:
                with st.expander("Suggested questions from your selection"):
                    for i,example in enumerate(prompts):
                        if st.button(example,key=f"suggest_{s.version}_{i}"):
                            s[key] = example
        placeholder = {"Research Insights":"Optional topic to prioritise","Ask":"What would you like to understand?", "Summarise":"Optional topic to emphasise",
                       "Compare":"Enter comparison criteria or leave blank for an overview"}
        q = st.text_area("Your question" if task=="Ask" else "Optional focus",
                         placeholder=placeholder[action], height=92, max_chars=400,key=key).strip()
        if task == "Ask" and len(names)>1:
            st.caption("Searching all selected papers. Select just one for questions about its goal or findings.")
        if task=="Ask" or compare:
            parts = decompose(q,compare)
            if len(parts)>1 or compare:
                st.caption(f"{len(parts)} parts · processed sequentially. Each part has its own evidence check.")
                with st.expander("Check the planned questions"):
                    for part in parts:
                        st.text(part)
        a, b = st.columns([3, 1])
        submit = a.button("Run research", type="primary", icon=":material/search:", width="stretch",
                          disabled=(model not in (available or []) and not (task=="Summarise" and mode==FAST)) or len(names)<(2 if compare else 1))
        def clear_chat():
            with store.connect() as db:
                db.execute("UPDATE workspace SET visible=0")
            s.history.clear()
            s[key] = ""
        b.button("Clear chat",width="stretch",on_click=clear_chat,
                 help="Clears conversation context. Documents and evaluation records stay available.")
    if submit:
        if task == "Ask" and not q:
            st.warning("Enter your question above.")
        else:
            instructions = {"Research Insights":"Research Insights.","Compare":"Compare the selected research.", "Summarise":"Summarise the paper.",
                            "Explain methodology":"Explain the methodology of this paper.",
                            "Identify findings":"Identify the main findings of this paper.",
                            "Identify limitations":"Identify the limitations reported by the authors."}
            question = q if task == "Ask" else f"{instructions[task]} {q}".strip()
            previous = (s.history[-1]["question"] if s.history and task == "Ask"
                        and set(names) == set(s.history[-1]["scope"])
                        and s.history[-1].get("version")==s.version else "")
            with st.status("Searching library") as progress:
                result = run(embedder(), s.library, names, question, mode, model, k, context,
                             compare, previous, status=progress.write, depth=depth)
                result["version"] = s.version
                progress.update(label="Research complete" if result["outcome"]=="accepted" else result["outcome"].capitalize(),
                                state="error" if result["outcome"]=="error" else "complete")
            s.history.append(result)
            s.records.append(stamp(result,task))
            if s.active=="papers" and all(n in s.loaded_ids for n in names):
                remember(result,s.loaded_ids)
    if s.history:
        st.subheader("Conversation")
        st.caption("Saved locally. Clear chat hides the conversation. Manage saved questions in Evaluation Dashboard → Research history.")
    for i, r in enumerate(reversed(s.history)):
        with st.expander("Latest response" if not i else f"{len(s.history)-i} · {r['question'][:80]}",
                         expanded=i==0 and r.get("version")==s.version and set(names)==set(r["scope"])):
            st.text(r["question"].removeprefix("Compare the selected research. ").removeprefix("Summarise the paper. "))
            st.text("Sources · " + ", ".join(map(short_name,r["scope"])),help=" · ".join(r["scope"]))
            show(r)


if page == "Research Assistant":
    assistant()
elif page == "Document Library":
    st.title(page)
    st.caption("Upload, preview and select papers for your next question.")
    library_switch()
    upload()
    st.subheader(collections[s.active])
    if s.active!="papers":
        if st.button("Clear library"):
            s.library.clear()
            activate(s.active,[])
        for name,(chunks,_) in list(s.library.items()):
            with st.expander(name):
                st.text(chunks[0].text)
                if st.button("Remove",key="remove"+name):
                    del s.library[name]
                    activate(s.active,s.library)
    else:
        st.caption("Deletion removes the stored document, its index and saved evaluations.")
        search = st.text_input("Search by title or filename").casefold().strip()
        matches = [d for d in metadata.values() if search in (d["title"]+" "+d["name"]).casefold()]
        if not matches:
            st.info("No matching documents." if metadata else "Upload a PDF or TXT to start your library.")
        if s.get("unloaded") and st.button("Restore saved papers"):
            s.unloaded = set()
            activate("papers",metadata)
        if s.papers and st.button("Clear library",help="Unload this session only. Saved papers return on restart."):
            s.unloaded = {d["id"] for d in metadata.values()}
            s.papers.clear()
            activate("papers",[])
        if s.papers:
            chosen = st.multiselect("Use in research",list(s.papers),default=s.scope,key=f"pick{s.version}")
            if st.button("Apply selection",disabled=not chosen):
                activate("papers",chosen)
        for d in matches:
            uid,name = d["id"],d["name"]
            with st.container(border=True):
                st.text(d["title"])
                st.text(short_name(name),help=name)
                status = "Indexed" if name in s.papers else "Unloaded" if uid in s.get("unloaded",set()) else "Index unavailable"
                pages = str(d["pages"])+" pages" if d["pages"] else "Text"
                st.caption(f"{status} · {pages} · {d['size']:,} bytes · {d['created']} UTC")
                if name in s.papers and st.button("Select only this document",key="only"+uid):
                    activate("papers",[name])
                if uid in s.failed:
                    st.error(s.failed[uid])
                    if st.button("Retry index",key="retry"+uid):
                        del s.failed[uid]
                        st.rerun()
                if st.toggle("Open document",key="open"+uid):
                    try:
                        data = store.original(uid)
                        pdf = name.lower().endswith(".pdf")
                        st.download_button("Download original",data,name,"application/pdf" if pdf else "text/plain",key="dl"+uid)
                        if pdf:
                            st.caption("Scroll within the preview to read more pages. Download the original to open it in your PDF reader.")
                            st.pdf(data,height=720,key="pdf"+uid)
                        else:
                            st.text(data.decode("utf-8-sig"))
                    except Exception as exc:
                        st.warning(f"Preview unavailable · {exc}")
                with st.expander("Delete document"):
                    confirmed = st.checkbox("Delete this local copy and its session results",key="confirm"+uid)
                    if st.button("Delete permanently",key="delete"+uid,disabled=not confirmed):
                        store.delete(uid)
                        s.failed.pop(uid,None)
                        activate("papers",[n for n in s.scope if n!=name])
elif page == "Evaluation Dashboard":
    dashboard(show,library_link,embedder,mode,model,k,context)
else:
    st.title("About & Settings")
    st.subheader("ResearchLens AI")
    st.write("Explore research papers on this computer. Each answer links back to passages you can check.")
    with st.container(border=True):
        st.markdown("**Your current settings**")
        st.text(f"{model} · {k} passages · {context} context tokens")
        st.caption("Open Advanced Settings in the sidebar to change the local model, lightweight mode or retrieval settings.")
    st.markdown("""
    **Getting started**

    1. Add a searchable PDF or text file in Document Library.
    2. Select your papers in Research Workspace. Ask a question, summarise one paper or compare up to four.
    3. Open the numbered passages to check the answer. Use Evaluation Dashboard to save a test and rate the results.

    **Privacy and storage**

    Your papers, questions, responses and saved evaluations stay in a local, unencrypted database. Clearing chat hides messages. Delete individual records from Evaluation Dashboard.
    Deleting a paper removes its saved evaluations. Exported copies remain on disk.

    **How answers are checked**

    Quick Answer checks citations and supporting text. Verified Answer adds a local model review and may try once more.
    Either mode can miss context or decline a valid question. Check the original passage before citing a result.
    """)
