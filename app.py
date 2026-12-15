import html
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv(override=True)

# ----------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------
API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
# Override with GEMINI_MODELS="model-a,model-b" in your .env if these change.
MODELS = [
    m.strip()
    for m in os.getenv("GEMINI_MODELS", "gemini-3.5-flash-lite").split(",")
    if m.strip()
]
HISTORY_FILE = "ai_visibility_history.csv"
NAV_OPTIONS = ["Dashboard", "AI Responses", "Prompt Detail", "History", "AI Assistant"]


def _st_version() -> tuple:
    parts = st.__version__.split(".")
    try:
        return int(parts[0]), int(re.match(r"\d+", parts[1]).group())
    except Exception:
        return (0, 0)


# Newer Streamlit replaced use_container_width with width="stretch".
STRETCH = {"width": "stretch"} if _st_version() >= (1, 50) else {"use_container_width": True}

st.set_page_config(
    page_title="Visibility Tracker",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------------
st.markdown(
    """
<style>
.stApp { background-color: #F5F7FB; color: #111827; }
.block-container { padding-top: 2rem; padding-bottom: 2.5rem; max-width: 1120px; }
section[data-testid="stSidebar"] { background-color: #11131C; border-right: 1px solid #1F2437; }
section[data-testid="stSidebar"] * { color: #E5E7EB; }
section[data-testid="stSidebar"] .stTextInput input,
section[data-testid="stSidebar"] .stTextArea textarea {
    background-color: #1C2030 !important;
    color: #F9FAFB !important;
    border: 1px solid #2A3045 !important;
    border-radius: 8px !important;
}
section[data-testid="stSidebar"] .stRadio > div { gap: 6px; }
section[data-testid="stSidebar"] .stRadio label {
    background: transparent;
    padding: 8px 12px;
    border-radius: 8px;
    cursor: pointer;
    font-weight: 500;
}
section[data-testid="stSidebar"] .stRadio label:has(input:checked) {
    background-color: #4F46E5 !important;
    color: #FFFFFF !important;
}
section[data-testid="stSidebar"] .stRadio label > div:first-child { display: none; }
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
    background-color: #EA580C !important;
    border: none !important;
    color: #FFFFFF !important;
    font-weight: 600 !important;
    border-radius: 8px !important;
    padding: 0.6rem 1rem !important;
}
section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
    background-color: #C2410C !important;
}
.vt-card {
    background: #FFFFFF; border: 1px solid #EAECF0; border-radius: 12px;
    padding: 20px 22px; margin-bottom: 18px; box-shadow: 0 1px 2px rgba(16,24,40,0.04);
}
.vt-kpi-label { font-size: 13px; color: #6B7280; margin-bottom: 6px; font-weight: 500; }
.vt-kpi-value { font-size: 30px; font-weight: 700; color: #111827; line-height: 1.15; }
.vt-kpi-sub { font-size: 12px; color: #6B7280; margin-top: 6px; }
.vt-kpi-sub-green { font-size: 12px; color: #16A34A; font-weight: 500; margin-top: 6px; }
.vt-badge-live {
    display: inline-block; background: #DCFCE7; color: #166534; font-size: 12px;
    font-weight: 600; padding: 5px 12px; border-radius: 999px;
}
.vt-badge-err {
    display: inline-block; background: #FEE2E2; color: #991B1B; font-size: 12px;
    font-weight: 600; padding: 5px 12px; border-radius: 999px;
}
.sov-row { display: flex; align-items: center; margin-bottom: 12px; font-size: 14px; }
.sov-name { width: 140px; color: #374151; font-weight: 500; }
.sov-name-target { width: 140px; color: #111827; font-weight: 700; }
.sov-track { flex: 1; height: 10px; background: #EEF2F6; border-radius: 999px; overflow: hidden; margin: 0 14px; }
.sov-fill-target { height: 100%; background: #4F46E5; border-radius: 999px; }
.sov-fill-comp { height: 100%; background: #8E94A4; border-radius: 999px; }
.sov-pct { width: 44px; text-align: right; color: #374151; font-weight: 500; }
.brand-pill { background: #EDE9FE; color: #111827; padding: 2px 7px; border-radius: 6px; font-weight: 600; }
.comp-pill { background: #F3F4F6; color: #111827; padding: 2px 7px; border-radius: 6px; font-weight: 500; }
.vt-table { width: 100%; border-collapse: collapse; font-size: 14px; }
.vt-table th {
    text-align: left; color: #6B7280; font-weight: 500; font-size: 12px;
    padding: 10px 8px; border-bottom: 1px solid #EAECF0;
}
.vt-table td { padding: 13px 8px; border-bottom: 1px solid #F3F4F6; color: #111827; }
</style>
""",
    unsafe_allow_html=True,
)

# ----------------------------------------------------------------------------
# Helpers: text, brands, HTML
# ----------------------------------------------------------------------------


def dedupe(names: list[str]) -> list[str]:
    seen, out = set(), []
    for n in names:
        n = n.strip()
        if n and n.lower() not in seen:
            seen.add(n.lower())
            out.append(n)
    return out


def build_pattern(brands: list[str]):
    """One regex matching any brand as a whole word (works for C++, .NET, etc.)."""
    names = sorted({b for b in brands if b}, key=len, reverse=True)
    if not names:
        return None
    return re.compile(
        r"(?<!\w)(" + "|".join(re.escape(n) for n in names) + r")(?!\w)", re.IGNORECASE
    )


def clean_response(text: str) -> str:
    """Strip markdown noise so responses read cleanly in plain HTML."""
    text = re.sub(r"\*\*(.+?)\*\*", r"\1", text, flags=re.DOTALL)
    text = re.sub(r"(?m)^\s*[\*\-]\s+", "• ", text)
    text = re.sub(r"(?m)^#{1,6}\s*", "", text)
    return text.strip()


def highlight_brands_html(text: str, target: str, brands: list[str]) -> str:
    """Single-pass highlight. Output has no blank lines, so it can't break the HTML block."""
    pattern = build_pattern(brands)
    if pattern is None:
        return html.escape(text).replace("\n", "<br>")
    out, last = [], 0
    for m in pattern.finditer(text):
        cls = "brand-pill" if m.group(0).lower() == target.lower() else "comp-pill"
        out.append(html.escape(text[last:m.start()]))
        out.append(f'<span class="{cls}">{html.escape(m.group(0))}</span>')
        last = m.end()
    out.append(html.escape(text[last:]))
    return "".join(out).replace("\r", "").replace("\n", "<br>")


def ordinal(n: int) -> str:
    if n <= 0:
        return "Not listed"
    return {1: "1st", 2: "2nd", 3: "3rd"}.get(n, f"{n}th")


def card(inner: str, style: str = "") -> str:
    return f'<div class="vt-card" style="{style}">{inner}</div>'


# ----------------------------------------------------------------------------
# Gemini API
# ----------------------------------------------------------------------------


def extract_text(data: dict) -> str:
    try:
        parts = data["candidates"][0]["content"]["parts"]
        return "".join(p.get("text", "") for p in parts).strip()
    except (KeyError, IndexError, TypeError):
        return ""


def call_gemini(contents: list[dict], key: str, system: str | None = None) -> tuple[str, str]:
    """Send a conversation to Gemini. Tries each model, retrying transient errors."""
    headers = {"Content-Type": "application/json", "x-goog-api-key": key}  # key in header, not URL
    payload: dict = {"contents": contents}
    if system:
        payload["systemInstruction"] = {"parts": [{"text": system}]}

    last_error = "No models configured."
    for model in MODELS:
        url = f"{API_BASE}/{model}:generateContent"
        for attempt in range(3):
            try:
                resp = requests.post(url, headers=headers, json=payload, timeout=45)
            except requests.RequestException as e:
                last_error = f"Network error with {model}: {type(e).__name__}"
                time.sleep(1.5 * (attempt + 1))
                continue

            if resp.status_code == 200:
                text = extract_text(resp.json())
                if text:
                    return text, model
                last_error = f"{model} returned an empty or blocked response."
                break

            last_error = f"API error {resp.status_code} from {model}: {resp.text[:300]}"
            if resp.status_code in (429, 500, 503):
                time.sleep(1.5 * (attempt + 1))
                continue
            break  # 400/403/404 etc: retrying won't help, try next model
    raise RuntimeError(last_error.replace(key, "***") if key else last_error)


def ask_once(prompt_text: str, key: str, concise: bool) -> tuple[str, str]:
    if concise:
        prompt_text = f"{prompt_text}\n\nKeep your answer under 150 words."
    text, model = call_gemini([{"role": "user", "parts": [{"text": prompt_text}]}], key)
    return clean_response(text), model


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------


def analyze_results(results: list[dict], brands: list[str], target: str) -> dict:
    pattern = build_pattern(brands)
    canon = {b.lower(): b for b in brands}
    ok_results = [r for r in results if r.get("response")]
    num_prompts = len(ok_results)

    brand_mentions = {b: 0 for b in brands}
    target_appeared, target_first = 0, 0
    target_positions: list[int] = []
    prompt_rows = []

    for idx, item in enumerate(results):
        text = item.get("response", "")
        first_pos: dict[str, int] = {}
        if text and pattern:
            for m in pattern.finditer(text):
                b = canon.get(m.group(0).lower())
                if b is None:
                    continue
                brand_mentions[b] += 1
                first_pos.setdefault(b, m.start())

        ranked = sorted(first_pos, key=first_pos.get)
        target_rank = ranked.index(target) + 1 if target in ranked else 0
        if text and target_rank > 0:
            target_appeared += 1
            target_positions.append(target_rank)
            if target_rank == 1:
                target_first += 1

        prompt_rows.append(
            {
                "idx": idx,
                "prompt": item["prompt"],
                "mentioned_count": len(first_pos),
                "total_brands": len(brands),
                "position": ordinal(target_rank) if text else "Error",
                "model": item.get("model") or "—",
                "response": text,
                "error": item.get("error", ""),
            }
        )

    total = sum(brand_mentions.values())
    sov_df = pd.DataFrame(
        [
            {
                "Brand": b,
                "Mentions": brand_mentions[b],
                "Share": round(brand_mentions[b] / total * 100, 1) if total else 0.0,
            }
            for b in brands
        ]
    ).sort_values("Mentions", ascending=False, kind="stable").reset_index(drop=True)

    target_row = sov_df[sov_df["Brand"] == target]
    target_sov = float(target_row["Share"].iloc[0]) if not target_row.empty else 0.0
    target_rank_overall = int(target_row.index[0]) + 1 if not target_row.empty else 1

    return {
        "num_prompts": num_prompts,
        "target_appeared": target_appeared,
        "mention_rate": round(target_appeared / num_prompts * 100) if num_prompts else 0,
        "target_sov": round(target_sov),
        "target_rank_overall": target_rank_overall,
        "avg_pos": round(sum(target_positions) / len(target_positions), 1) if target_positions else 0.0,
        "first_count": target_first,
        "sov_df": sov_df,
        "prompt_rows": prompt_rows,
    }


# ----------------------------------------------------------------------------
# History persistence
# ----------------------------------------------------------------------------


def load_history() -> list[dict]:
    try:
        if os.path.exists(HISTORY_FILE):
            return pd.read_csv(HISTORY_FILE).to_dict("records")
    except Exception:
        pass
    return []


def save_history(rows: list[dict]) -> None:
    try:
        pd.DataFrame(rows).to_csv(HISTORY_FILE, index=False)
    except Exception:
        pass  # history still lives in session_state if the disk write fails


# ----------------------------------------------------------------------------
# Session state
# ----------------------------------------------------------------------------
st.session_state.setdefault("nav_radio", "Dashboard")
st.session_state.setdefault("run", None)  # the brand/prompts/results of the last check
st.session_state.setdefault("selected_prompt_idx", 0)
st.session_state.setdefault("chat_messages", [])
if "history" not in st.session_state:
    st.session_state["history"] = load_history()


def go_to(page: str, prompt_idx: int | None = None) -> None:
    """Button callback: runs before the next rerun, so it may set the radio's key."""
    st.session_state["nav_radio"] = page
    if prompt_idx is not None:
        st.session_state["selected_prompt_idx"] = prompt_idx


def sync_selected_prompt() -> None:
    st.session_state["selected_prompt_idx"] = st.session_state["detail_select"]


# ----------------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### Visibility Tracker")
    st.radio("Navigation", NAV_OPTIONS, label_visibility="collapsed", key="nav_radio")

    st.markdown("<hr style='border-color:#262B3D; margin:14px 0;'>", unsafe_allow_html=True)
    st.markdown(
        "<div style='font-size:11px; letter-spacing:0.06em; color:#9CA3AF; margin-bottom:4px;'>YOUR BRAND</div>",
        unsafe_allow_html=True,
    )
    target_brand = st.text_input(
        "Your Brand", value="", placeholder="e.g. HubSpot",
        label_visibility="collapsed", key="target_brand",
    )

    st.markdown(
        "<div style='font-size:11px; letter-spacing:0.06em; color:#9CA3AF; margin-top:10px; margin-bottom:4px;'>COMPETITORS (ONE PER LINE)</div>",
        unsafe_allow_html=True,
    )
    competitors_input = st.text_area(
        "Competitors", value="", placeholder="Salesforce\nMailchimp\nActiveCampaign\nBrevo",
        height=105, label_visibility="collapsed", key="competitors",
    )

    st.markdown(
        "<div style='font-size:11px; letter-spacing:0.06em; color:#9CA3AF; margin-top:10px; margin-bottom:4px;'>PROMPTS (ONE PER LINE)</div>",
        unsafe_allow_html=True,
    )
    prompts_text = st.text_area(
        "Prompts", value="",
        placeholder="Best B2B marketing automation platform for startups?\nCompare top CRM tools for mid-market teams.",
        height=115, label_visibility="collapsed", key="prompts_editor",
    )

    concise = st.checkbox("Ask for short answers (under 150 words)", value=True, key="concise")
    run_clicked = st.button("Run Live AI Check", type="primary", key="run_btn", **STRETCH)

clean_target = target_brand.strip()
competitors = [c.strip() for c in competitors_input.split("\n") if c.strip()]
sidebar_brands = dedupe(([clean_target] if clean_target else []) + competitors)
prompts = [p.strip() for p in prompts_text.split("\n") if p.strip()]
api_key = os.getenv("GEMINI_API_KEY", "").strip()

# ----------------------------------------------------------------------------
# Run the check
# ----------------------------------------------------------------------------
run_succeeded = False
if run_clicked:
    if not api_key:
        st.error("No GEMINI_API_KEY found in .env. Please add it and restart the app.")
    elif not clean_target:
        st.warning("Please enter your brand name in the sidebar.")
    elif not prompts:
        st.warning("Please enter at least one prompt in the sidebar.")
    else:

        def worker(p: str) -> dict:
            try:
                answer, model = ask_once(p, api_key, concise)
                return {"prompt": p, "response": answer, "model": model, "error": ""}
            except Exception as e:  # one failed prompt must not wipe out the rest
                return {"prompt": p, "response": "", "model": "", "error": str(e)}

        with st.spinner(f"Checking {len(prompts)} prompt(s) in parallel..."):
            with ThreadPoolExecutor(max_workers=min(5, len(prompts))) as executor:
                collected = list(executor.map(worker, prompts))

        if not any(r["response"] for r in collected):
            st.error(f"Every request failed. First error: {collected[0]['error']}")
        else:
            # Freeze the brands used for this run so later sidebar edits can't change the results.
            st.session_state["run"] = {
                "target": clean_target,
                "brands": sidebar_brands,
                "results": collected,
            }
            st.session_state["selected_prompt_idx"] = 0
            summary = analyze_results(collected, sidebar_brands, clean_target)
            st.session_state["history"].insert(
                0,
                {
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M"),
                    "Brand": clean_target,
                    "Prompts": summary["num_prompts"],
                    "Mention Rate": f"{summary['mention_rate']}%",
                    "Share of Voice": f"{summary['target_sov']}%",
                    "Avg Position": summary["avg_pos"],
                },
            )
            save_history(st.session_state["history"])
            run_succeeded = True

if run_succeeded:
    st.rerun()

run = st.session_state["run"]
has_results = run is not None
if has_results:
    run_target, run_brands = run["target"], run["brands"]
    stats = analyze_results(run["results"], run_brands, run_target)
else:
    run_target, run_brands, stats = clean_target, sidebar_brands, None

page = st.session_state["nav_radio"]

# ----------------------------------------------------------------------------
# PAGE: Dashboard
# ----------------------------------------------------------------------------
if page == "Dashboard":
    head_l, head_r = st.columns([5, 1])
    with head_l:
        st.markdown("## AI Search Visibility")
        subtitle = html.escape(run_target) if run_target else "your brand"
        st.markdown(
            f"<div style='color:#6B7280; margin-top:-10px; margin-bottom:18px;'>How often AI assistants mention and recommend {subtitle} versus competitors.</div>",
            unsafe_allow_html=True,
        )
    with head_r:
        if has_results:
            st.markdown(
                "<div style='text-align:right; padding-top:8px;'><span class='vt-badge-live'>Live AI data</span></div>",
                unsafe_allow_html=True,
            )

    if not has_results:
        st.markdown(
            card(
                '<div style="font-size:18px; font-weight:700; color:#111827; margin-bottom:8px;">No visibility results yet</div>'
                '<div style="font-size:14px; color:#6B7280;">Enter <strong>Your Brand</strong>, any <strong>Competitors</strong>, '
                "and your <strong>Prompts</strong> in the sidebar, then click <strong>Run Live AI Check</strong>.</div>",
                "text-align:center; padding:48px 24px;",
            ),
            unsafe_allow_html=True,
        )
    else:
        failed = [r for r in run["results"] if r.get("error")]
        if failed:
            st.warning(f"{len(failed)} of {len(run['results'])} prompt(s) failed and are excluded from the metrics.")

        k1, k2, k3, k4 = st.columns(4)
        avg_display = stats["avg_pos"] if stats["avg_pos"] > 0 else "—"
        with k1:
            st.markdown(
                card(
                    f'<div class="vt-kpi-label">Mention rate</div><div class="vt-kpi-value">{stats["mention_rate"]}%</div>'
                    f'<div class="vt-kpi-sub-green">{stats["target_appeared"]} of {stats["num_prompts"]} prompts</div>'
                ),
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                card(
                    f'<div class="vt-kpi-label">Share of voice</div><div class="vt-kpi-value">{stats["target_sov"]}%</div>'
                    f'<div class="vt-kpi-sub">Rank {stats["target_rank_overall"]} of {len(run_brands)} brands</div>'
                ),
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                card(
                    f'<div class="vt-kpi-label">Avg. position</div><div class="vt-kpi-value">{avg_display}</div>'
                    '<div class="vt-kpi-sub">Order of first mention</div>'
                ),
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                card(
                    f'<div class="vt-kpi-label">Mentioned first</div><div class="vt-kpi-value">{stats["first_count"]}</div>'
                    '<div class="vt-kpi-sub">Prompts</div>'
                ),
                unsafe_allow_html=True,
            )

        bars_html = ""
        for _, row in stats["sov_df"].iterrows():
            is_target = row["Brand"].lower() == run_target.lower()
            name_cls = "sov-name-target" if is_target else "sov-name"
            fill_cls = "sov-fill-target" if is_target else "sov-fill-comp"
            width_pct = max(2, row["Share"]) if row["Share"] > 0 else 0
            bars_html += (
                '<div class="sov-row">'
                f'<div class="{name_cls}">{html.escape(row["Brand"])}</div>'
                f'<div class="sov-track"><div class="{fill_cls}" style="width:{width_pct}%;"></div></div>'
                f'<div class="sov-pct">{round(row["Share"])}%</div>'
                "</div>"
            )
        st.markdown(
            card(f'<div style="font-size:16px; font-weight:700; margin-bottom:16px;">Share of voice by brand</div>{bars_html}'),
            unsafe_allow_html=True,
        )

        pr_l, pr_r = st.columns([4, 1])
        with pr_l:
            st.markdown("### Prompts and responses")
        with pr_r:
            st.button("Open all responses", key="open_all_btn", on_click=go_to, args=("AI Responses",))

        rows_html = "".join(
            f"<tr><td>{html.escape(pr['prompt'])}</td>"
            f"<td>{pr['mentioned_count']} of {pr['total_brands']}</td>"
            f"<td>{pr['position']}</td></tr>"
            for pr in stats["prompt_rows"]
        )
        st.markdown(
            card(
                '<table class="vt-table"><thead><tr><th>Prompt</th><th>Brands mentioned</th><th>Position</th></tr></thead>'
                f"<tbody>{rows_html}</tbody></table>",
                "padding:12px 20px;",
            ),
            unsafe_allow_html=True,
        )

        sel = min(st.session_state["selected_prompt_idx"], len(stats["prompt_rows"]) - 1)
        preview = stats["prompt_rows"][sel]
        if preview["response"]:
            body = highlight_brands_html(preview["response"], run_target, run_brands)
        else:
            body = f'<span class="vt-badge-err">Request failed</span><br>{html.escape(preview["error"])}'
        st.markdown(
            card(
                '<div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">'
                '<span style="font-size:16px; font-weight:700;">Response preview</span>'
                f'<span style="font-size:12px; color:#6B7280;">{html.escape(preview["model"])}, prompt {sel + 1}</span></div>'
                f'<div style="font-size:14px; line-height:1.7; color:#1F2937;">{body}</div>'
            ),
            unsafe_allow_html=True,
        )
        st.button("Open full response and highlights →", key="open_detail_btn", on_click=go_to, args=("Prompt Detail", sel))

# ----------------------------------------------------------------------------
# PAGE: AI Responses
# ----------------------------------------------------------------------------
elif page == "AI Responses":
    st.markdown("## AI Responses")
    if not has_results:
        st.info("No AI responses yet. Enter your brand, competitors, and prompts in the sidebar, then click **Run Live AI Check**.")
    else:
        for pr in stats["prompt_rows"]:
            if pr["response"]:
                badge = f'<span class="vt-badge-live">{pr["position"]} · {pr["mentioned_count"]}/{pr["total_brands"]} brands</span>'
                body = highlight_brands_html(pr["response"], run_target, run_brands)
            else:
                badge = '<span class="vt-badge-err">Failed</span>'
                body = html.escape(pr["error"])
            st.markdown(
                card(
                    '<div style="display:flex; justify-content:space-between; gap:12px; margin-bottom:8px;">'
                    f'<strong>Prompt {pr["idx"] + 1}: {html.escape(pr["prompt"])}</strong>{badge}</div>'
                    f'<div style="font-size:14px; line-height:1.7;">{body}</div>'
                ),
                unsafe_allow_html=True,
            )

# ----------------------------------------------------------------------------
# PAGE: Prompt Detail
# ----------------------------------------------------------------------------
elif page == "Prompt Detail":
    st.markdown("## Prompt Detail")
    if not has_results:
        st.info("No prompt details yet. Run a live AI check from the sidebar first.")
    else:
        labels = [f"Prompt {r['idx'] + 1}: {r['prompt']}" for r in stats["prompt_rows"]]
        start = min(st.session_state["selected_prompt_idx"], len(labels) - 1)
        chosen = st.selectbox(
            "Select a prompt",
            range(len(labels)),
            index=start,
            format_func=lambda i: labels[i],
            key="detail_select",
            on_change=sync_selected_prompt,
        )
        item = stats["prompt_rows"][chosen]
        if item["response"]:
            body = highlight_brands_html(item["response"], run_target, run_brands)
        else:
            body = f'<span class="vt-badge-err">Request failed</span><br>{html.escape(item["error"])}'
        st.markdown(
            card(
                f'<div style="font-size:12px; color:#6B7280; margin-bottom:6px;">Model: {html.escape(item["model"])} · '
                f'Your position: {item["position"]}</div>'
                f'<div style="font-size:15px; line-height:1.75;">{body}</div>'
            ),
            unsafe_allow_html=True,
        )

# ----------------------------------------------------------------------------
# PAGE: History
# ----------------------------------------------------------------------------
elif page == "History":
    st.markdown("## Run History")
    if not st.session_state["history"]:
        st.info("No runs yet. Click **Run Live AI Check** in the sidebar to record your first run.")
    else:
        hist_df = pd.DataFrame(st.session_state["history"])
        st.dataframe(hist_df, **STRETCH)
        st.download_button(
            "Download History CSV",
            hist_df.to_csv(index=False).encode("utf-8"),
            file_name="ai_visibility_history.csv",
            mime="text/csv",
        )

# ----------------------------------------------------------------------------
# PAGE: AI Assistant
# ----------------------------------------------------------------------------
elif page == "AI Assistant":
    st.markdown("## AI Marketing Assistant")
    st.markdown(
        "<div style='color:#6B7280; margin-top:-10px; margin-bottom:16px;'>Ask for GEO recommendations, competitor insights, or content ideas.</div>",
        unsafe_allow_html=True,
    )

    for msg in st.session_state["chat_messages"]:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    user_msg = st.chat_input("Ask about AI search visibility or marketing strategy...")

    if user_msg:
        if not api_key:
            st.error("No GEMINI_API_KEY found in .env.")
        else:
            with st.chat_message("user"):
                st.write(user_msg)

            if has_results:
                sov_summary = ", ".join(
                    f"{r['Brand']}: {round(r['Share'])}% ({r['Mentions']} mentions)"
                    for _, r in stats["sov_df"].iterrows()
                )
                data_block = (
                    f"Target brand: {run_target}\n"
                    f"Mention rate: {stats['mention_rate']}% ({stats['target_appeared']} of {stats['num_prompts']} prompts)\n"
                    f"Share of voice: {stats['target_sov']}% ({sov_summary})\n"
                    f"Average position: {stats['avg_pos']}\n"
                    f"Mentioned-first count: {stats['first_count']}\n"
                )
            else:
                data_block = "No visibility check has been run yet.\n"

            system = (
                "You are an expert GEO (Generative Engine Optimization) and marketing strategist. "
                "Give practical, concise, marketing-focused answers.\n\n"
                f"Latest visibility data:\n{data_block}"
            )

            # Send recent history so follow-up questions keep their context.
            history = st.session_state["chat_messages"][-12:]
            contents = [
                {"role": "user" if m["role"] == "user" else "model", "parts": [{"text": m["content"]}]}
                for m in history
            ] + [{"role": "user", "parts": [{"text": user_msg}]}]

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        reply, _ = call_gemini(contents, api_key, system=system)
                        st.write(reply)
                        st.session_state["chat_messages"].append({"role": "user", "content": user_msg})
                        st.session_state["chat_messages"].append({"role": "assistant", "content": reply})
                    except Exception as e:
                        st.error(f"Could not get response: {e}")

    if st.session_state["chat_messages"]:
        st.button("Clear chat", key="clear_chat", on_click=lambda: st.session_state.update(chat_messages=[]))