"""NFL Play-Caller dashboard.

    .venv/bin/streamlit run app.py

Two pages, picked at the top:
  Call sheet - set any situation in the sidebar and get ranked calls (views/call_sheet.py)
  Live       - share the game on screen; it reads the scorebug and calls the play (views/live.py)
"""
import streamlit as st

st.set_page_config(page_title="NFL Play-Caller", page_icon="🏈", layout="wide")

from ui import inject_css  # noqa: E402  (also puts src/ on the path)
from recommend import DATA_INFO  # noqa: E402

inject_css()
page = st.navigation([st.Page("views/call_sheet.py", title="Call sheet", default=True),
                      st.Page("views/live.py", title="Live", url_path="live")], position="top")
st.html(f'<div class="pc-top"><h1 class="pc-title">NFL Play-Caller</h1>'
        f'<div class="pc-fresh">Data through {DATA_INFO["last_game"]} · rosters week {DATA_INFO["roster_week"]}</div></div>')
page.run()
