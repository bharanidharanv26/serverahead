"""Serve the existing dashboard at the root URL using Streamlit's ASGI interface."""
from pathlib import Path


from fastapi import FastAPI
import streamlit as st

st.config.set_option("global.developmentMode", False)
st.config.set_option("server.fileWatcherType", "none")
st.config.set_option("browser.gatherUsageStats", False)
dashboard = st.App(Path(__file__).resolve().parent / "dashboard" / "app.py")
# Let Streamlit start lazily on the first request, even without ASGI lifespan events.
app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
app.mount("/", dashboard)
