"""Public landing page for BioSynth Her (InnovateHER Women's Health & Wellness)."""

from __future__ import annotations

import streamlit as st

from ui.utils_assets import get_asset_data_uri


def _go_to_auth(mode: str = "Sign In") -> None:
    st.session_state["auth_mode"] = mode
    st.session_state["view"] = "auth"
    st.rerun()


def _enter_demo_guest() -> None:
    st.session_state["current_user"] = {
        "name": "Demo Guest",
        "email": "guest@biosynth-her.demo",
        "focus": "Cycle Wellness",
        "is_guest": True,
    }
    st.session_state["view"] = "dashboard"
    st.rerun()


def render_landing_page() -> None:
    """Renders the women-centered BioSynth Her landing page."""
    dna_uri = get_asset_data_uri("dna-helix-her-still.svg") or get_asset_data_uri("dna-helix-still.svg")
    hero_uri = get_asset_data_uri("hero_womens_wellness.png")
    pcos_uri = get_asset_data_uri("feature_pcos.png")
    gest_uri = get_asset_data_uri("feature_gestational.png")
    cycle_uri = get_asset_data_uri("feature_cycle_forecast.png")

    logo_img = (
        f'<img src="{dna_uri}" alt="BioSynth Her emblem" />'
        if dna_uri
        else ""
    )

    # Top Navigation Bar
    nav_left, nav_btn1, nav_btn2 = st.columns([6.4, 1.3, 1.5], gap="small")
    with nav_left:
        st.markdown(
            f"""
            <div class="her-navbar">
                <div class="her-nav-brand">
                    {logo_img}
                    <span class="her-nav-title">BioSynth Her</span>
                    <span class="her-nav-tag">Women's Metabolic Twin</span>
                </div>
                <div class="her-nav-links">
                    <a href="#why-womens-health">Why Women's Health</a>
                    <a href="#how-it-works">How It Works</a>
                    <a href="#safety">Safety</a>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with nav_btn1:
        st.write("")
        if st.button("Log In", key="landing_nav_login", use_container_width=True, type="secondary"):
            _go_to_auth("Sign In")
    with nav_btn2:
        st.write("")
        if st.button("Get Started", key="landing_nav_start", use_container_width=True, type="primary"):
            _go_to_auth("Create Account")

    # Split Hero Section
    hero_left, hero_right = st.columns([1.15, 1.0], gap="large")

    with hero_left:
        st.markdown(
            """
            <div class="her-hero-shell">
                <div class="her-eyebrow-pill">InnovateHER Hackathon · Women's Health &amp; Wellness</div>
                <h1 class="her-hero-headline">
                    Proactive Glucose Intelligence, <span>Designed for Her</span>
                </h1>
                <p class="her-hero-sub">
                    Women's metabolic rhythms shift across menstrual phases, PCOS, pregnancy, and perimenopause—yet
                    standard glucose tools rarely reflect her lived physiology. <strong>BioSynth Her</strong> pairs
                    up to 60 minutes of continuous glucose history with synthetic EHR context to forecast potential
                    excursions above 180 mg/dL up to <strong>120 minutes ahead</strong>.
                </p>
                <div class="her-stat-strip">
                    <div class="her-stat-item">
                        <div class="her-stat-val">60 Min</div>
                        <div class="her-stat-lbl">Recent CGM window</div>
                    </div>
                    <div class="her-stat-item">
                        <div class="her-stat-val">120 Min</div>
                        <div class="her-stat-lbl">Ahead excursion horizon</div>
                    </div>
                    <div class="her-stat-item">
                        <div class="her-stat-val">18 + 11</div>
                        <div class="her-stat-lbl">Trajectory &amp; EHR signals</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        cta_col1, cta_col2, _ = st.columns([1.15, 1.15, 0.8])
        with cta_col1:
            if st.button("Get Started", key="hero_get_started", use_container_width=True, type="primary"):
                _go_to_auth("Create Account")
        with cta_col2:
            if st.button("Try Live Demo", key="hero_try_demo", use_container_width=True, type="secondary"):
                _enter_demo_guest()

    with hero_right:
        if hero_uri:
            st.markdown(
                f"""
                <div class="her-visual-frame">
                    <img src="{hero_uri}" alt="Woman checking her continuous glucose wellness insights" />
                    <div class="her-floating-badge her-floating-top">
                        <div class="her-badge-kicker">Predictive Horizon</div>
                        <strong>120-Min Ahead Forecast</strong>
                    </div>
                    <div class="her-floating-badge her-floating-bottom">
                        <div class="her-badge-kicker">Personalized Care</div>
                        <strong>Cycle &amp; PCOS Aware Context</strong>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="her-hero-shell" style="text-align:center; padding: 64px 28px;">
                    <div class="her-badge-kicker">BioSynth Her</div>
                    <h3>120-Minute Metabolic Digital Twin</h3>
                    <p style="color:#6E5A6F;">Cycle, PCOS, Gestational, and Perimenopause Wellness Insights</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Why Women Need a Metabolic Twin
    st.markdown(
        """
        <div class="her-section-header" id="why-womens-health">
            <div class="her-section-kicker">Why Women's Health Needs This</div>
            <h2 class="her-section-title">Why Women Need a Metabolic Twin</h2>
            <p class="her-section-desc">
                Estrogen, progesterone, cortisol, and life-stage transitions continuously reshape insulin sensitivity.
                A proactive digital twin helps surface rising glucose momentum before a spike happens.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3, gap="medium")
    cards = [
        (
            c1,
            pcos_uri,
            "PCOS & Insulin Sensitivity",
            "PCOS &amp; Metabolic Resilience",
            "Up to 70% of women with PCOS experience hidden insulin resistance. Early 2-hour excursion cues "
            "support mindful meal pairing and post-meal movement without guesswork.",
        ),
        (
            c2,
            gest_uri,
            "Gestational & Maternal Care",
            "Gestational Glucose Support",
            "During pregnancy, placental hormones rapidly shift glucose tolerance. Anticipating postprandial "
            "rises 120 minutes ahead supports calm, proactive maternal wellness tracking.",
        ),
        (
            c3,
            cycle_uri,
            "Hormonal & Cycle Shifts",
            "Cycle-Aware 120-Min Forecasting",
            "Luteal-phase progesterone surges and perimenopause transitions can elevate baseline variability. "
            "Continuous trajectory intelligence adapts to every week of her rhythm.",
        ),
    ]

    for col, img_uri, pill, title, body in cards:
        with col:
            img_block = f'<img src="{img_uri}" class="her-impact-img" alt="{title}" />' if img_uri else ""
            st.markdown(
                f"""
                <div class="her-impact-card">
                    {img_block}
                    <div class="her-impact-body">
                        <span class="her-impact-pill">{pill}</span>
                        <h3 class="her-impact-title">{title}</h3>
                        <p class="her-impact-text">{body}</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # How It Works
    st.markdown(
        """
        <div class="her-section-header" id="how-it-works">
            <div class="her-section-kicker">Under the Hood</div>
            <h2 class="her-section-title">How BioSynth Her Works</h2>
            <p class="her-section-desc">
                Built on a leakage-safe predictive runtime that uses only historical telemetry available at or before
                the prediction timestamp.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    s1, s2, s3 = st.columns(3, gap="medium")
    steps = [
        (
            s1,
            "1",
            "60-Min CGM History",
            "Ingests continuous glucose readings up to 60 minutes prior to the evaluation moment, computing "
            "18 trajectory features including velocity, range, and stability.",
        ),
        (
            s2,
            "2",
            "Synthetic EHR + AI Fusion",
            "Pairs trajectory dynamics with 11 encoded synthetic EHR context features through our trained "
            "BioSynthTwin pipeline—never peeking at future CGM values.",
        ),
        (
            s3,
            "3",
            "120-Min Ahead Excursion Alert",
            "Estimates the probability of crossing 180 mg/dL within the next 2 hours and lets you explore "
            "gentle counterfactual habits like a post-meal walk.",
        ),
    ]

    for col, num, title, desc in steps:
        with col:
            st.markdown(
                f"""
                <div class="her-step-card">
                    <div class="her-step-num">{num}</div>
                    <div class="her-step-title">{title}</div>
                    <p class="her-step-text">{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Footer & Clinical Safety Disclaimer
    st.markdown(
        """
        <footer class="her-footer" id="safety">
            <div class="her-hackathon-badge">
                InnovateHER Hackathon · Girls Who Code — Women's Health &amp; Wellness Track
            </div>
            <p style="font-size: 0.85rem; color: #2D1E2F; font-weight: 600; margin: 4px 0 8px;">
                Non-Clinical Research Proof-of-Concept Disclaimer
            </p>
            <p style="font-size: 0.80rem; color: #6E5A6F; max-width: 820px; margin: 0 auto; line-height: 1.65;">
                BioSynth Her is an educational and research proof of concept built with synthetic participant EHR and CGM
                demonstration data. It is <strong>not clinically validated</strong>, is not a medical device, and must
                <strong>not</strong> be used to diagnose conditions, guide medical care, or calculate insulin dosing.
            </p>
        </footer>
        """,
        unsafe_allow_html=True,
    )
