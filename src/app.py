import os
import json
import hashlib
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv

# LangChain
from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage

load_dotenv()

DATA_PATH = Path("data/ld_simulation.csv")
CACHE_DIR = Path(".cache")
CACHE_DIR.mkdir(exist_ok=True)

st.set_page_config(page_title="L&D Agent", layout="wide")
st.title("L&D Recommendation Agent")

# -------------------------
# Helpers
# -------------------------
def file_cache_key(model: str, temperature: float, employee_row: dict) -> str:
    payload = {"model": model, "temperature": temperature, "employee": employee_row}
    raw = json.dumps(payload, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()

def cache_get(key: str):
    p = CACHE_DIR / f"{key}.json"
    if p.exists():
        return json.loads(p.read_text())
    return None

def cache_set(key: str, value: dict):
    p = CACHE_DIR / f"{key}.json"
    p.write_text(json.dumps(value, indent=2))

def build_prompt(emp: dict) -> str:
    # Adjust these column names if your CSV differs
    name = emp.get("name") or emp.get("employee_name") or ""
    role = emp.get("role") or emp.get("current_role") or ""
    level = emp.get("level") or ""
    function = emp.get("function") or emp.get("department") or ""
    current_skills = emp.get("current_skills") or ""
    skill_gaps = emp.get("skill_gaps") or ""
    career_goal = emp.get("career_goal") or ""

    return f"""
Employee profile:
- Name: {name}
- Role: {role}
- Level: {level}
- Function: {function}
- Current skills: {current_skills}
- Skill gaps: {skill_gaps}
- Career goal (6-12 months): {career_goal}

Task:
Create a personalized learning plan with:
1) Technical resources (3-5)
2) Soft skills resources (2-4)
3) Leadership/management resources (2-4)

For each item include:
- title
- type (course/book/article/project)
- time_estimate_hours
- justification (1-2 sentences tied to gaps + goal)

Return VALID JSON only with keys:
technical, soft_skills, leadership, summary.
""".strip()

def offline_plan(emp: dict) -> dict:
    """Fallback when there is no quota / no API key."""
    name = emp.get("name") or emp.get("employee_name") or "Employee"
    role = emp.get("role") or emp.get("current_role") or "role"
    gaps = (emp.get("skill_gaps") or "").split("|") if isinstance(emp.get("skill_gaps"), str) else []
    gaps = [g.strip() for g in gaps if g.strip()]

    return {
        "summary": f"Offline plan for {name} ({role}). Model call unavailable, so this is a baseline plan you can refine once quota is enabled.",
        "technical": [
            {
                "title": "SQL for Data Analysis (project-based)",
                "type": "course",
                "time_estimate_hours": 10,
                "justification": "Builds query fluency for reporting and ad-hoc analysis. Useful across RevOps workflows."
            },
            {
                "title": "Spreadsheet modeling and forecasting templates",
                "type": "project",
                "time_estimate_hours": 6,
                "justification": "Improves analytical rigor and repeatable pipeline/forecast workflows."
            },
            {
                "title": "Metrics design: North Star + leading indicators",
                "type": "article",
                "time_estimate_hours": 2,
                "justification": "Connects operational metrics to business outcomes. Helps prioritize what to measure."
            }
        ],
        "soft_skills": [
            {
                "title": "Stakeholder management in cross-functional teams",
                "type": "article",
                "time_estimate_hours": 2,
                "justification": "Helps drive alignment and reduce rework with Sales, Marketing, and CS partners."
            },
            {
                "title": "Writing crisp decision memos",
                "type": "project",
                "time_estimate_hours": 3,
                "justification": "Turns analysis into decisions. Useful for exec updates and operating reviews."
            }
        ],
        "leadership": [
            {
                "title": "Managing up: goals, updates, and tradeoffs",
                "type": "article",
                "time_estimate_hours": 2,
                "justification": "Improves clarity with your manager and speeds decisions."
            },
            {
                "title": "Operating cadence design (weekly/monthly)",
                "type": "project",
                "time_estimate_hours": 4,
                "justification": "Creates repeatable rhythms for pipeline, forecasting, and initiative tracking."
            }
        ],
        "_notes": {
            "detected_skill_gaps": gaps
        }
    }

# -------------------------
# Load dataset
# -------------------------
if not DATA_PATH.exists():
    st.error("Missing data/ld_simulation.csv. Create it first.")
    st.stop()

df = pd.read_csv(DATA_PATH)

# Make sure we have at least name/role columns for display
if "name" not in df.columns:
    df["name"] = df.get("employee_name", pd.Series([""] * len(df)))
if "role" not in df.columns:
    df["role"] = df.get("current_role", pd.Series([""] * len(df)))

left, right = st.columns([1, 2])

with left:
    st.subheader("Employees")

    def employee_label(i: int) -> str:
        return f"{df.loc[i, 'name']} – {df.loc[i, 'role']}"

    idx = st.selectbox(
        "Select employee",
        options=df.index.tolist(),
        format_func=employee_label,
    )

    model = st.text_input("Model", value=os.getenv("OPENAI_MODEL", "gpt-5.2"))
    temperature = st.slider("Temperature", 0.0, 1.0, 0.2, 0.05)
    use_cache = st.checkbox("Use local cache (avoid re-billing on repeats)", value=True)
    run_btn = st.button("Generate plan")

emp = df.loc[idx].to_dict()

with right:
    st.subheader("Profile")
    st.json(emp)

    if run_btn:
        key = file_cache_key(model=model, temperature=float(temperature), employee_row=emp)

        # 1) Cache hit first (always)
        if use_cache:
            hit = cache_get(key)
            if hit:
                st.success("Loaded from cache (no model call).")
                st.json(hit)
                st.stop()

        # 2) If no API key, use offline plan
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            plan = offline_plan(emp)
            cache_set(key, plan)
            st.warning("No OPENAI_API_KEY found. Showing offline plan and caching it.")
            st.json(plan)
            st.stop()

        # 3) Try model call, but handle quota errors cleanly
        try:
            llm = ChatOpenAI(model=model, temperature=float(temperature))
            messages = [
                SystemMessage(content="You are an L&D partner. Be practical. Return valid JSON only."),
                HumanMessage(content=build_prompt(emp)),
            ]
            resp = llm.invoke(messages).content

            parsed = json.loads(resp)  # will throw if invalid
            cache_set(key, parsed)
            st.success("Generated new plan.")
            st.json(parsed)

        except Exception as e:
            # If quota/rate issues, fall back and cache offline plan
            msg = str(e)
            if "insufficient_quota" in msg or "RateLimitError" in msg or "429" in msg:
                plan = offline_plan(emp)
                cache_set(key, plan)
                st.warning("Quota/rate limit hit. Showing offline plan and caching it.")
                st.json(plan)
            else:
                st.error("Unexpected error:")
                st.exception(e)
