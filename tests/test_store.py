import pytest
import numpy as np
import document_store as store


class Model:
    def encode(self,texts,**kwargs):
        return np.ones((len(texts),384),dtype=np.float32)/np.sqrt(384.)


def fail():
    pytest.fail("unexpected re-index")


def test_reload_duplicate_delete():
    data=b"Rain is common in winter."
    uid,(_,index)=store.save("rain.txt",data,Model)
    chunks,restored=store.restore(uid,fail)
    assert store.original(uid)==data
    assert chunks[0].source=="rain.txt" and restored.words==index.words
    np.testing.assert_equal(index.reconstruct(0),restored.reconstruct(0))
    with pytest.raises(ValueError):
        store.save("copy.txt",data,fail)
    with pytest.raises(ValueError):
        store.save("../bad.txt",data,fail)
    store.delete(uid)
    assert not store.catalog()
    with pytest.raises(ValueError):
        store.original(uid)


@pytest.mark.parametrize("field",["version","vectors","chunks"])
def test_rebuild(field):
    uid,_=store.save("a.txt",b"Rainfall was measured every week.",Model)
    with store.connect() as db:
        db.execute(f"UPDATE documents SET {field}=NULL")
    assert store.restore(uid,Model)[1].ntotal==1
    assert store.restore(uid,fail)[1].ntotal==1
