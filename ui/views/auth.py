"""Frontend-only Sign In and Account Registration view for BioSynth Her."""

from __future__ import annotations

import re

import streamlit as st

from ui.utils_assets import get_asset_data_uri

WELLNESS_FOCUS_OPTIONS = [
    "PCOS & Insulin Sensitivity",
    "Gestational Monitoring",
    "Cycle Wellness",
    "Perimenopause Wellness",
    "General Metabolic Health",
]


def _ensure_auth_state() -> None:
    if "registered_users" not in st.session_state:
        # Pre-seeded demo account for quick testing; stored strictly in session_state
        st.session_state["registered_users"] = {
            "maya@biosynth-her.demo": {
                "name": "Maya Lin",
                "email": "maya@biosynth-her.demo",
                "password": "demo1234",
                "focus": "PCOS & Insulin Sensitivity",
            }
        }
    if "auth_mode" not in st.session_state:
        st.session_state["auth_mode"] = "Sign In"


def _is_valid_email(email: str) -> bool:
    return bool(re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", email.strip()))


def render_auth_page() -> None:
    """Renders the split-screen login / registration card."""
    _ensure_auth_state()

    botanical_uri = get_asset_data_uri("auth_botanical.png")
    dna_uri = get_asset_data_uri("dna-helix-her-still.svg") or get_asset_data_uri("dna-helix-still.svg")

    top_left, top_right = st.columns([1.4, 5.6])
    with top_left:
        if st.button("← Back to Home", key="auth_back_home", type="secondary"):
            st.session_state["view"] = "landing"
            st.rerun()
    with top_right:
        logo_tag = f'<img src="{dna_uri}" style="width:26px;height:32px;object-fit:contain;" alt="" />' if dna_uri else ""
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;justify-content:flex-end;gap:10px;padding-top:6px;">
                {logo_tag}
                <span class="her-nav-title" style="font-size:1.25rem;">BioSynth Her</span>
                <span class="her-nav-tag">Demo Workspace Access</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.write("")

    left_col, right_col = st.columns([0.95, 1.15], gap="large")

    with left_col:
        art_img = (
            f'<img src="{botanical_uri}" alt="Calm botanical wellness artwork" />'
            if botanical_uri
            else '<div style="height:520px;"></div>'
        )
        st.markdown(
            f"""
            <div class="her-auth-left">
                {art_img}
                <div class="her-auth-overlay">
                    <span class="her-eyebrow-pill" style="background:rgba(255,255,255,0.16);color:#FDF8F6;border-color:rgba(255,255,255,0.28);width:fit-content;">
                        Women's Metabolic Intelligence
                    </span>
                    <div class="her-auth-quote">
                        “When we design health intelligence around women's biology, prevention becomes personal, calm, and proactive.”
                    </div>
                    <div class="her-auth-caption">
                        BioSynth Her · InnovateHER Hackathon · Frontend Demo Session (Synthetic Data Only)
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        st.markdown(
            """
            <div class="her-auth-panel-header">
                <div class="her-section-kicker" style="margin-bottom:4px;">Welcome to BioSynth Her</div>
                <h2 class="her-serif" style="margin:0 0 6px 0; font-size:1.75rem;">
                    Enter Your Wellness Twin
                </h2>
                <p style="margin:0; font-size:0.88rem; color:#6E5A6F;">
                    Sign in, create a local session profile, or launch instantly as a Demo Guest.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        # Prominent 1-click guest entry for hackathon judges
        if st.button(
            "Continue as Demo Guest (One-Click Access)",
            key="auth_demo_guest_btn",
            use_container_width=True,
            type="primary",
        ):
            st.session_state["current_user"] = {
                "name": "Demo Guest",
                "email": "guest@biosynth-her.demo",
                "focus": "PCOS & Insulin Sensitivity",
                "is_guest": True,
            }
            st.session_state["view"] = "dashboard"
            st.rerun()

        st.markdown(
            "<div style='text-align:center;color:#6E5A6F;font-size:0.78rem;margin:10px 0 6px;'>— or sign in / register locally —</div>",
            unsafe_allow_html=True,
        )

        default_tab_idx = 1 if st.session_state.get("auth_mode") == "Create Account" else 0
        tab_labels = ["Sign In", "Create Account"]
        if default_tab_idx == 1:
            tab_create, tab_signin = st.tabs(["Create Account", "Sign In"])
        else:
            tab_signin, tab_create = st.tabs(tab_labels)

        with tab_signin:
            with st.form("her_signin_form", clear_on_submit=False):
                si_email = st.text_input(
                    "Email",
                    placeholder="maya@biosynth-her.demo",
                    help="Try pre-seeded demo account: maya@biosynth-her.demo / demo1234",
                )
                si_password = st.text_input("Password", type="password", placeholder="••••••••")
                submitted_signin = st.form_submit_button("Sign In to Dashboard", use_container_width=True, type="primary")

            if submitted_signin:
                normalized_email = si_email.strip().lower()
                users = st.session_state["registered_users"]
                if not normalized_email or not si_password:
                    st.error("Please enter both your email and password.")
                elif not _is_valid_email(normalized_email):
                    st.error("Please enter a valid email address.")
                elif normalized_email not in users:
                    st.error("No local session account found for that email. Switch to Create Account or continue as Demo Guest.")
                elif users[normalized_email]["password"] != si_password:
                    st.error("Incorrect password for this demo account.")
                else:
                    acct = users[normalized_email]
                    st.session_state["current_user"] = {
                        "name": acct["name"],
                        "email": acct["email"],
                        "focus": acct.get("focus", "Cycle Wellness"),
                        "is_guest": False,
                    }
                    st.session_state["view"] = "dashboard"
                    st.rerun()

            st.caption("Tip: Pre-seeded demo credentials — `maya@biosynth-her.demo` / `demo1234`")

        with tab_create:
            with st.form("her_register_form", clear_on_submit=False):
                reg_name = st.text_input("Full Name", placeholder="e.g., Ananya Sharma")
                reg_email = st.text_input("Email Address", placeholder="ananya@example.com")
                reg_password = st.text_input("Password (min 6 characters)", type="password", placeholder="Create a password")
                reg_focus = st.selectbox(
                    "Wellness Focus (Optional)",
                    options=WELLNESS_FOCUS_OPTIONS,
                    index=0,
                )
                submitted_reg = st.form_submit_button("Create Account & Enter", use_container_width=True, type="primary")

            if submitted_reg:
                clean_name = reg_name.strip()
                clean_email = reg_email.strip().lower()
                if len(clean_name) < 2:
                    st.error("Please enter your name (at least 2 characters).")
                elif not _is_valid_email(clean_email):
                    st.error("Please provide a valid email address.")
                elif len(reg_password) < 6:
                    st.error("Please choose a password of at least 6 characters.")
                else:
                    st.session_state["registered_users"][clean_email] = {
                        "name": clean_name,
                        "email": clean_email,
                        "password": reg_password,
                        "focus": reg_focus,
                    }
                    st.session_state["current_user"] = {
                        "name": clean_name,
                        "email": clean_email,
                        "focus": reg_focus,
                        "is_guest": False,
                    }
                    st.session_state["view"] = "dashboard"
                    st.success(f"Welcome, {clean_name}! Opening your BioSynth Her dashboard...")
                    st.rerun()
