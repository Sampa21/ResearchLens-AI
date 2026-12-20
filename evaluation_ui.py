"""Current activity and intentionally saved document evaluations."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4
import json
import pandas as pd
import streamlit as st
from document_store import connect
from workflow import FAST, CHECK, run

MODES = {FAST:"Quick Answer", CHECK:"Verified Answer"}
RATINGS = ["Unrated","Correct","Partly correct","Incorrect"]


def stamp(row,task):
    row.update(run_id=uuid4().hex, task=task,
               recorded=datetime.now().astimezone().isoformat(timespec="seconds"))
    return row


def history():
    with connect() as db:
        return [dict(json.loads(x["result"]),rating=x["rating"]) for x in
                db.execute("SELECT result,rating FROM evaluations ORDER BY rowid")]


def save(rows,uid):
    with connect() as db:
        db.executemany("INSERT INTO evaluations(id,document,result) VALUES(?,?,?)",
                       [(r["run_id"],uid,json.dumps(r,ensure_ascii=False)) for r in rows])


def citation(r):
    if r["outcome"] not in ("accepted","partial") and r.get("citation_valid") is not False:
        return "No answer checked"
    return {True:"Passed", False:"Failed", None:"Not checked"}[r.get("citation_valid")]


def exported(rows):
    records = []
    for r in rows:
        review = (r["reviews"] or [{}])[-1]
        records.append(dict(date=r["recorded"],documents=", ".join(r["scope"]),task=r["task"],
            question=r["question"],model=r["model"],mode=MODES[r["mode"]],answer=r["answer"],
            outcome=r["outcome"],citation_check=citation(r),seconds=r["seconds"],
            expected=r.get("expected",""),reference_evidence=r.get("reference",""),
            manual=r["rating"],revisions=r["revisions"],reason=r["reason"],
            groundedness=review.get("groundedness"),relevance=review.get("relevance"),
            completeness=review.get("completeness"),claims_checked=len(r["claims"]),
            searches=len(r["searches"])+sum(len(p["trace"]["searches"]) for p in r.get("parts",[])),
            sources=" | ".join(f"[{e['ref']}] {e['source']} p.{e['page'] or '-'} {e['chunk']}" for e in r["evidence"]),
            pair=r.get("pair",""),run_id=r["run_id"]))
    frame = pd.DataFrame(records)
    safe = frame.map(lambda x: "'" + x if isinstance(x,str) and x.lstrip().startswith(("=","+","-","@")) else x)
    return safe.to_csv(index=False).encode("utf-8-sig")


def new_test(embedder,mode,model,k,context):
    s = st.session_state
    st.subheader("Evaluate a document")
    st.caption("Runs and ratings are saved locally with the paper. References are for your review only.")
    if not s.papers:
        st.info("Add a PDF or TXT, or restore saved papers in Document Library.")
        return
    names = list(s.papers)
    default = next((n for n in s.scope if n in names),names[0])
    name = st.selectbox("Document to evaluate",names,index=names.index(default),format_func=short_name)
    if len(name)>45:
        st.text(name)
    uid = s.loaded_ids[name]
    with st.form("evaluate"+uid):
        q = st.text_area("Evaluation question",max_chars=400)
        expected = st.text_area("Expected answer (optional)")
        reference = st.text_area("Supporting passage and page (optional)")
        both = st.checkbox("Compare Quick Answer and Verified Answer")
        st.caption("Otherwise runs "+MODES[mode]+". Both modes use the same question and document.")
        submit = st.form_submit_button("Run evaluation",type="primary")
    if submit:
        if not q.strip():
            st.warning("Enter a question first.")
            return
        pair = uuid4().hex
        rows = []
        for choice in ([FAST,CHECK] if both else [mode]):
            with st.spinner("Running "+MODES[choice]):
                r = run(embedder(),s.papers,[name],q.strip(),choice,model,k,context)
            stamp(r,"Evaluation")
            r.update(expected=expected,reference=reference,pair=pair)
            rows.append(r)
        save(rows,uid)
        s.records.extend(rows)
        s.latest_pair = pair
    latest = [r for r in s.records if r.get("pair") and r["pair"]==s.get("latest_pair") and r["scope"]==[name]]
    if latest:
        st.success("Saved locally. Open Saved evaluations to review sources, rate or export.")
        st.text(latest[0]["question"])
        for col,r in zip(st.columns(len(latest)),latest):
            with col.container(border=True):
                st.write(MODES[r["mode"]])
                st.caption(f"{r['outcome'].title()} · {r['seconds']:.2f} s · Citations: {citation(r)}")
                st.text(r["answer"])


def review(rows,show,view):
    s = st.session_state
    if not rows:
        st.info("Ask a question in Research Workspace or choose New evaluation to get started.")
        return
    a,b,c,d = st.columns(4)
    doc = a.selectbox("Document",sorted({n for r in rows for n in r["scope"]}),format_func=short_name,index=None,placeholder="All papers",key=view+"doc")
    mode = b.selectbox("Answer mode",list(MODES.values()),index=None,placeholder="Both modes",key=view+"mode")
    task = c.selectbox("Task",sorted({r["task"] for r in rows}),index=None,placeholder="All tasks",key=view+"task")
    day = d.date_input("Date",value=None,key=view+"day")
    rows = [r for r in rows if (not doc or doc in r["scope"]) and (not mode or MODES[r["mode"]]==mode)
            and (not task or r["task"]==task) and (not day or r["recorded"][:10]==day.isoformat())]
    if not rows:
        st.info("No matching activity. Clear a filter to see more runs.")
        return
    counts = [sum(r["outcome"]==x for r in rows) for x in ("accepted","partial","abstained","error")]
    passed,failed = [sum(citation(r)==x for r in rows) for x in ("Passed","Failed")]
    cards = [("Questions",len({r.get("pair",r["run_id"]) for r in rows})),
             ("Answers",sum(counts[:2])),("Abstentions",counts[2]),
             ("Citation checks",f"{passed}/{passed+failed}" if passed+failed else "—"),
             ("Average time",f"{sum(r['seconds'] for r in rows)/len(rows):.2f} s")]
    for col,(title,value) in zip(st.columns(5),cards):
        col.metric(title,value,border=True)
    st.caption(f"{len(rows)} runs · {counts[1]} partial answers · {counts[3]} errors · {failed} failed citation checks. "
               "Checks show passed / checked. Two modes count as two runs of one evaluation question.")
    st.subheader("Question history")
    lookup = {f"{i+1} · {r['recorded'][:16].replace('T',' ')} · {MODES[r['mode']]} · {r['question'][:95]}":r
              for i,r in reversed(list(enumerate(rows)))}
    row = lookup[st.selectbox("Inspect a run",list(lookup),key=view+"run")]
    if any(len(n)>45 for n in row["scope"]):
        with st.expander("Full document names"):
            for n in row["scope"]:
                st.text(n)
    with st.container(border=True):
        st.text(row["question"].removeprefix("Compare the selected research. ").removeprefix("Summarise the paper. "))
        st.caption(" · ".join([*map(short_name,row["scope"]),row["task"],MODES[row["mode"]],f"{row['seconds']:.2f} s"]))
        st.write(f"**{row['outcome'].title()}** · Automated citation check: {citation(row)}")
        answer = row["answer"]
        if row.get("comparison"):
            answer = "\n\n".join(f"{p['label']} · {short_name(p['paper'])}\n{p['answer']}" for p in row["parts"])
        st.text(answer)
        if row["outcome"]!="accepted" and not row["reason"].startswith("Remove or correct unsupported claims"):
            st.text(row["reason"])
        with st.expander("Sources and passages"):
            if not row["evidence"]:
                st.caption("No passages retrieved.")
            cited = {ref for claim in row["claims"] for ref in claim.get("supported_by",[])}
            if row["outcome"] not in ("accepted","partial"):
                cited = set()
            grouped = {}
            for e in row["evidence"]:
                key = (e["source"],e["page"],e.get("original",e["text"]))
                grouped.setdefault(key,[]).append(e["ref"])
            for (name,page,text),refs in sorted(grouped.items(),key=lambda item:not cited.intersection(item[1])):
                label = " · ".join(f"[{ref}] {'Cited' if ref in cited else 'Context'}" for ref in refs)
                st.text(f"{label} · {short_name(name)} · page {page or '—'}",help=name)
                st.text(text)
        for key,label in [("expected","Expected answer"),("reference","Reference evidence")]:
            if row.get(key):
                st.write(label)
                st.text(row[key])
        st.caption("Check the answer against the source. Automated checks cannot establish correctness.")
        uid = row["run_id"]
        rating = st.radio("Manual correctness",RATINGS,index=RATINGS.index(row["rating"]),horizontal=True,key="grade"+uid+view)
        if rating!=row["rating"]:
            table = "evaluations" if "pair" in row else "workspace"
            with connect() as db:
                updated = db.execute(f"UPDATE {table} SET rating=? WHERE id=?",(rating,uid)).rowcount
            if updated:
                st.success("Rating saved locally.")
            else:
                st.caption("Rating applies only to this session.")
            row["rating"] = rating
        for i,r in enumerate(s.records):
            if r["run_id"]==uid:
                r["rating"] = rating
                s.manual["This session",i] = rating
    rated = [r for r in rows if r["rating"]!="Unrated"]
    st.caption(f"Manual review · {len(rated)} rated · {sum(r['rating']=='Correct' for r in rated)} fully correct · {len(rows)-len(rated)} unrated")
    left,right = st.columns(2)
    left.download_button("Export CSV",exported(rows),"evaluations.csv","text/csv")
    right.download_button("Export full trace",json.dumps(rows,ensure_ascii=False,indent=2).encode(),"traces.json","application/json")
    diagnostics(row)
    if view in ("Research history","Saved evaluations"):
        with st.expander("Remove this record"):
            if st.button("Delete this record only",key="forget"+uid):
                table = "workspace" if view=="Research history" else "evaluations"
                with connect() as db:
                    db.execute(f"DELETE FROM {table} WHERE id=?",(uid,))
                s.history = [r for r in s.history if r["run_id"]!=uid]
                s.records = [r for r in s.records if r["run_id"]!=uid]
                st.rerun()


def short_name(name):
    return name if len(name)<=45 else name[:28]+"…"+name[-14:]


def diagnostics(row):
    traces = [p["trace"] for p in row.get("parts",[])] or [row]
    with st.expander("Advanced Diagnostics"):
        st.caption("Checks are automated. Similarity measures retrieval match, not correctness.")
        with st.expander("Retrieval"):
            for i,t in enumerate(traces,1):
                st.text(f"{i}. {t['question']}")
                for event in t["searches"]:
                    score = event.get("score")
                    st.caption(event["stage"] + (f" · signal {score:.3f}" if isinstance(score,(float,int)) else ""))
                for e in t["evidence"]:
                    score = e.get("similarity")
                    st.text(f"[{e['ref']}] {short_name(e['source'])} · {e['chunk']}"+
                            (f" · cosine {score:.3f}" if score is not None else ""))
        with st.expander("Claim verification"):
            st.caption("References here use the numbering within each part.")
            for i,t in enumerate(traces,1):
                st.caption(f"Part {i} · {len(t['claims'])} claims")
                for j,c in enumerate(t["claims"],1):
                    for check in c.get("checks",[]):
                        details = " · ".join(f"{k} {v}" for k,v in check.items() if isinstance(v,(str,float,int)) and len(str(v))<60)
                        st.text(f"Claim {j} · {details}")
        with st.expander("Reviewer scores"):
            if not any(t["reviews"] for t in traces):
                st.caption("No model review recorded for this run.")
            for i,t in enumerate(traces,1):
                for j,r in enumerate(t["reviews"],1):
                    st.text(f"Part {i}, review {j} · support {r['groundedness']}/5 · relevance {r['relevance']}/5 · coverage {r['completeness']}/5")
                    st.text(r["feedback"])
        with st.expander("Revisions"):
            for i,t in enumerate(traces,1):
                st.text(f"Part {i} · {t['revisions']} revisions · {t['reason']}")
                for attempt in t["attempts"]:
                    if attempt.get("feedback"):
                        st.text(attempt["feedback"])
        with st.expander("Configuration"):
            st.text(f"{row['model']} · {row.get('k','—')} passages · {row.get('context','—')} tokens")
            st.caption("Current thresholds")
            for key,value in json.loads(Path("thresholds.json").read_text()).items():
                st.text(f"{key.title()} · {value}")


def workspace_history(visible=False):
    with connect() as db:
        sql = "SELECT result,rating FROM workspace" + (" WHERE visible=1" if visible else "") + " ORDER BY rowid"
        return [dict(json.loads(x["result"]),rating=x["rating"]) for x in db.execute(sql)]


def remember(row,ids):
    with connect() as db:
        db.execute("INSERT INTO workspace(id,result) VALUES (?,?)",(row["run_id"],json.dumps(row,ensure_ascii=False)))
        db.executemany("INSERT INTO workspace_sources VALUES (?,?)",[(row["run_id"],ids[n]) for n in row["scope"]])


def dashboard(show,library_link,embedder,mode,model,k,context):
    st.title("Evaluation Dashboard")
    st.caption("Review answers, check their sources and record your own assessment.")
    view = st.segmented_control("View",["Session activity","Research history","New evaluation","Saved evaluations"],
                                default="Session activity",selection_mode="single") or "Session activity"
    if not st.session_state.papers:
        library_link()
    if view=="New evaluation":
        new_test(embedder,mode,model,k,context)
    else:
        rows = history() if view=="Saved evaluations" else workspace_history() if view=="Research history" else st.session_state.records
        for r in rows:
            r.setdefault("rating","Unrated")
        review(rows,show,view)
