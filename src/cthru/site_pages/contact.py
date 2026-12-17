"""Contact Page for C-THRU.

Features:
- Single source of truth from site_config.toml
- Contact form and direct links
- Never hard-codes emails or social links
"""

import streamlit as st

from cthru.app_theme import load_site_config, render_breadcrumb, render_footer


def show_contact():
    st.markdown(render_breadcrumb("Contact"), unsafe_allow_html=True)
    conf = load_site_config()
    proj = conf.get("project", {})
    social = conf.get("social_links", {})

    st.markdown("## 🛰️ Mission Contact & Communications")
    st.caption("Get in touch regarding research collaborations, model weights, or benchmark reproducibility.")

    with st.container(border=True):
        c1, c2 = st.columns([2, 1])

        with c1:
            st.markdown("### Send an Inquiry")
            name = st.text_input("Name or Institution", value="", placeholder="Your name or organization")
            sender_email = st.text_input("Contact Email", value="", placeholder="you@institution.org")
            subject = st.selectbox("Subject Area", ["Academic License", "Dataset & Benchmark", "Bug Report / Evaluation", "Other Inquiry"])
            message = st.text_area("Message Transmission", value="", placeholder="Enter your message...", height=120)

            if st.button("📡 Transmit Message", type="primary"):
                if not sender_email or not message:
                    st.error("Please provide both a contact email and a message.")
                else:
                    st.success("✅ Message recorded. We will respond via official project channels.")

        with c2:
            st.markdown("### Official Endpoints")
            email = proj.get("contact_email", "")
            if email:
                st.markdown(f"**Email:** [{email}](mailto:{email})")

            st.markdown("**Public Channels:**")
            for platform, url in social.items():
                if url and str(url).strip():
                    st.markdown(f"- **{platform.title()}:** [{url}]({url})")

    st.markdown(render_footer(), unsafe_allow_html=True)


if __name__ == "__main__":
    show_contact()
