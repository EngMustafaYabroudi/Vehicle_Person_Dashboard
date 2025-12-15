import streamlit as st

# -----------------------------------
# Streamlit Page Config
# -----------------------------------
st.set_page_config(
    page_title="AI Dashboard",
    page_icon="🤖",
    layout="wide"
)

# -----------------------------------
# Sidebar Styling
# -----------------------------------
st.markdown("""
<style>
[data-testid="stSidebar"] { padding: 25px 15px !important; }
.sidebar-btn button { width: 100% !important; padding: 12px 0 !important;
                      font-size: 18px !important; border-radius: 10px !important;
                      margin-bottom: 12px !important; }
.sidebar-btn button:hover { background-color: #e6e6e6 !important; }
</style>
""", unsafe_allow_html=True)


# -----------------------------------
# Sidebar Navigation
# -----------------------------------
with st.sidebar:

    st.markdown("<div class='sidebar-container'></div>", unsafe_allow_html=True)

    if st.button("👤 Person Detection"):
        st.session_state.page = "Person_Detection"

    if st.button("🚗 Vehicle Detection"):
        st.session_state.page = "Vehicle_Detection"


    if st.button("📊 Analytics"):
        st.session_state.page = "Analytics"

    if st.button("ℹ️ About"):
        st.session_state.page = "About"


# -----------------------------------
# Default First Page
# -----------------------------------
if "page" not in st.session_state:
    st.session_state.page = "Person_Detection"


# -----------------------------------
# Page Router
# -----------------------------------
if st.session_state.page in ["Person_Detection", "Vehicle_Detection"]:
    from views.detection_page import detection_page
    mode = "person" if st.session_state.page == "Person_Detection" else "vehicle"
    detection_page(mode)

elif st.session_state.page == "Vehicle_Color":
    import views.vehicle_color as page
    page.vehicle_color_page()

elif st.session_state.page == "Analytics":
    import views.analytics as page
    page.analytics_page()

elif st.session_state.page == "About":
    import views.about as page
    page.about_page()
