from unittest.mock import Mock
import json
import pytest
from document_processor import process
from retrieval import build
from tests.test_core import embed
from workflow import run,FAST,CHECK
from evaluation_ui import workspace_history, remember, stamp
from tests.test_store import Model
import document_store as store


def test_scoped_overview_and_feedback():
    content = (b"1. Introduction\nThe survey considered river changes over time.\n"
               b"2. Methods\n2.1. Sampling\nWe measured rainfall at three sites during the summer.\n"
               b"3. Results\nAnnual rainfall increased during the observation period.")
    lib = {"river.txt":build(embed,process("river.txt",content))}
    reply = "We measured rainfall at three sites during the summer [1]."
    def score(value):
        return json.dumps(dict(groundedness=value,relevance=value,completeness=value,feedback="Check scope"))
    for mode,answers in [(FAST,["INSUFFICIENT"]),(CHECK,[reply,score(2),reply,score(5)])]:
        call = Mock(side_effect=answers)
        r=run(embed,lib,list(lib),"What does the Methodology section explain?",mode,"model",call=call)
        assert r["outcome"]=="accepted" and r["citation_valid"]
        assert r["claims"][0]["supported_by"]==[1]
        assert {e["section"] for e in r["evidence"]}=={"2.1. Sampling"}
        assert len(r["reviews"])==(2 if mode==CHECK else 0)
        assert r["revisions"]==int(mode==CHECK)
        assert call.call_count==len(answers)
    r=run(embed,lib,list(lib),"What travel budget was reported in the Methods section?",FAST,"model",
          call=lambda *args:"INSUFFICIENT")
    assert r["outcome"]=="abstained"


def test_workspace_multi_source_cleanup():
    ids = {n:store.save(n,n.encode()+b" sample text.",Model)[0] for n in ["a.txt","b.txt"]}
    row = stamp(dict(scope=list(ids),question="Compare",answer="Response",evidence=[{"ref":1}]),"Compare")
    remember(row,ids)
    with store.connect() as db:
        db.execute("UPDATE workspace SET rating='Incorrect', visible=0")
    assert not workspace_history(visible=True)
    assert workspace_history()[0]["rating"]=="Incorrect"
    assert workspace_history()[0]["evidence"]==row["evidence"]
    store.delete(ids["b.txt"])
    assert not workspace_history()
    assert store.original(ids["a.txt"]).startswith(b"a.txt")


def test_pdf_spacing_on_overprinted_space():
    from io import BytesIO
    from pypdf import PdfWriter
    from pypdf.generic import NameObject, DecodedStreamObject, DictionaryObject
    writer=PdfWriter()
    page=writer.add_blank_page(600,800)
    font=DictionaryObject({NameObject("/"+k):NameObject("/"+v) for k,v in
                           dict(Type="Font",Subtype="Type1",BaseFont="Helvetica").items()})
    page["/Resources"][NameObject("/Font")]=DictionaryObject({NameObject("/F1"):font})
    stream=DecodedStreamObject()
    stream.set_data(b"BT /F1 10 Tf 1 0 0 1 10 700 Tm (trea) Tj 1 0 0 1 27 700 Tm ( ) Tj 1 0 0 1 27.01 700 Tm (tment 3.5 mg) Tj ET")
    page[NameObject("/Contents")]=writer._add_object(stream)
    output=BytesIO()
    writer.write(output)
    chunk=process("sample.pdf",output.getvalue())[0]
    assert chunk.page==1 and "treatment 3.5 mg" in chunk.text


def test_units_and_structured_abstract():
    from workflow import section_extract
    from verification import check_claims
    text = "Results: The volume was 10 cm³ and the dose was 1.5 µg at 20 °C."
    chunk = process("a.txt",("Abstract\n"+text).encode())[0]
    assert text in chunk.text
    evidence = [dict(text=text,original=chunk.text,section="Abstract",ref=1)]
    answer = section_extract(evidence)
    assert check_claims(answer,evidence)[0]["checks"][0]["verdict"]=="exact"
