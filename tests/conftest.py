import pytest
import streamlit as st


@pytest.fixture(autouse=True)
def isolated_resources(monkeypatch,tmp_path):
    monkeypatch.setenv("RESEARCHLENS_HOME",str(tmp_path))
    # AppTest reruns share the default process cache, including mocked encoders.
    st.cache_resource.clear()
    yield
    st.cache_resource.clear()
