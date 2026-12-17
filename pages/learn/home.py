"""Patient questions with a preview and a link into the selected topic."""
import streamlit as st

from urneuro.education import view as V
from urneuro.education.home import TOPICS

V.style()
st.html(V._NO_SIDEBAR)
st.html("""
<style>
.st-key-learn_home [data-testid="stElementContainer"]:has(h1){
  min-height:0!important;background:none!important;padding:0!important;border:0!important;margin:0!important}
.st-key-learn_home h1::before{display:none!important}
.stApp .st-key-learn_home h1{font-size:clamp(25px,3vw,34px)!important;color:inherit!important;letter-spacing:-.03em}
.st-key-learn_home [data-testid="stButtonGroup"] button{
  border:0!important;border-bottom:2px solid transparent!important;background:none!important;border-radius:0!important;
  padding:5px 6px!important;min-height:40px!important}
.st-key-learn_home [data-testid="stButtonGroup"] button[aria-pressed="true"],
.st-key-learn_home [data-testid="stButtonGroup"] button[aria-checked="true"]{
  border-bottom-color:currentColor!important;font-weight:650!important}
.st-key-learn_home [data-testid="stButtonGroup"] button[aria-checked="true"] p{font-weight:650!important}
.stApp .edu-emergency b{color:color-mix(in srgb,#d54a42 65%,var(--text-color,currentColor))}
.stApp .st-key-learn_home h2{border:0;padding:0!important;margin:0 0 10px!important;
  font-size:clamp(25px,2.6vw,34px)!important;line-height:1.13;letter-spacing:-.025em}
.st-key-learn_home [role="radiogroup"]{gap:0!important;width:100%}
.st-key-learn_home [role="radiogroup"] label{display:flex;width:100%;align-items:center;
  min-height:56px;padding:13px 0;border-top:1px solid var(--line-2);margin:0!important;cursor:pointer}
.st-key-learn_home [data-testid="stRadioGroup"]>div,.st-key-learn_home [data-testid="stRadioOption"]{
  width:100%!important;max-width:none!important}
.st-key-learn_home [data-testid="stRadioOption"]>div>div:first-child{display:none}
.st-key-learn_home [data-testid="stRadioOption"]>div{gap:0!important}
.st-key-learn_home [data-testid="stWidgetLabel"]{display:none!important}
.st-key-learn_home [role="radiogroup"] label>div:last-child{padding:0!important;flex:1}
.st-key-learn_home [role="radiogroup"] label p{font-size:clamp(17px,1.55vw,21px)!important;line-height:1.3}
.st-key-learn_home [role="radiogroup"] label:has(:checked) p{font-weight:650;color:var(--accent)}
.st-key-learn_home [role="radiogroup"] label:has(:checked)::after{content:"←";font-size:22px;color:var(--accent)}
.st-key-learn_home [role="radiogroup"] label:hover p{text-decoration:underline;text-underline-offset:4px}
.st-key-learn_home [role="radiogroup"] label:has(:focus-visible){outline:2px solid var(--accent);outline-offset:2px}
.stApp .st-key-learn_feature{width:100%;background:#0b0b0c;color:#fff;gap:0!important;padding:0 clamp(22px,3vw,44px) 26px}
.st-key-learn_feature::before{content:"";display:block;align-self:stretch;height:clamp(235px,21vw,330px);margin:0 clamp(-44px,-3vw,-22px);
  background:linear-gradient(transparent 46%,#0b0b0c),url("app/static/brand/hero_fsaverage.png") center/cover}
.stApp .st-key-learn_feature h2{color:white!important}
.stApp .st-key-learn_feature p{font-size:16px;line-height:1.5;color:#e4e1e8}
.stApp .st-key-learn_feature [data-testid="stPageLink"] a{padding:8px 0;min-height:44px}
.stApp .st-key-learn_feature [data-testid="stPageLink"] a *{color:#d4bdf6!important;font-weight:600}
.st-key-learn_feature a:hover{text-decoration:underline}
@media(max-width:760px){
  .st-key-learn_home [data-testid="stHorizontalBlock"]{gap:12px!important;flex-direction:column;align-items:stretch!important}
  .st-key-learn_home .st-key-learn_top{gap:4px!important;align-items:flex-start!important}
  .st-key-learn_home [data-testid="stColumn"]{width:100%!important;flex:auto!important}
  .stApp .st-key-learn_feature{padding:18px 16px 10px 33%;position:relative}
  .st-key-learn_feature::before{position:absolute;inset:0 70% 0 0;margin:0;height:100%;
    background:linear-gradient(90deg,transparent 50%,#0b0b0c),url("app/static/brand/hero_fsaverage.png") center/cover}
  .stApp .st-key-learn_feature h2{font-size:22px!important;margin-bottom:6px!important}
  .stApp .st-key-learn_feature p{font-size:14px}
  .st-key-learn_home [role="radiogroup"] label{min-height:46px;padding:10px 0}
  .st-key-learn_home [role="radiogroup"] label:has(:checked)::after{content:"↑"}
}
</style>
""")

with st.container(key="learn_home"):
    with st.container(horizontal=True, horizontal_alignment="distribute", vertical_alignment="center", key="learn_top"):
        st.title("Urneuro for Patients", width="content")
        with st.container(width="content"):
            V.level_picker()
    left, right = st.columns([42, 54], gap="large")
    with right:
        st.header("What would you like to know?", anchor=False)
        selected = st.radio("Choose a question", TOPICS, format_func=lambda topic: topic.question,
                            key="learn_question", label_visibility="collapsed", width="stretch")
    with left.container(key="learn_feature"):
        st.html(f'<div aria-live="polite"><h2>{selected.title}</h2><p>{selected.summary}</p></div>')
        st.page_link(f"pages/learn/{selected.page}.py", label=selected.action + " →")

st.header("In an emergency")
c1, c2 = st.columns(2)
with c1:
    V.emergency("seizure")
with c2:
    V.emergency("stroke")
V.disclaimer()
