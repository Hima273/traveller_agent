import streamlit as st
from langgraph.graph import StateGraph
from langchain_google_genai import ChatGoogleGenerativeAI
import resend
import os


from dotenv import load_dotenv
load_dotenv()

# =======================
# 🔑 LOAD API KEYS FROM ENVIRONMENT
# =======================
GOOGLE_KEY = os.getenv("GOOGLE_API_KEY")
RESEND_KEY = os.getenv("RESEND_API_KEY")

if not GOOGLE_KEY:
    st.error("❌ GOOGLE_API_KEY not found in environment variables!")
if not RESEND_KEY:
    st.error("❌ RESEND_API_KEY not found in environment variables!")

resend.api_key = RESEND_KEY

# Initialize Gemini LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    google_api_key=GOOGLE_KEY,
    temperature=0.3
)

# ==== APP UI ====
st.title("🧳 AI Travel Planner")
st.write("Plan your perfect trip using AI — hotels, spots, food, and cost estimates.")

# ==== FORM ====
with st.form("travel_form"):
    destination = st.text_input("Destination", "Hyderabad")
    area = st.text_input("Preferred Area", "HITEC City")
    duration = st.number_input("Duration (Days)", min_value=1, value=3)
    budget = st.number_input("Total Budget (₹)", min_value=1000, value=7000)
    travel_type = st.selectbox("Travel Type", ["budget", "luxury", "adventure"])
    interests = st.multiselect(
        "Interests", 
        ["sightseeing", "local food", "history", "shopping"], 
        default=["sightseeing", "local food"]
    )
    email = st.text_input("Email (Optional — get plan in inbox)")
    submitted = st.form_submit_button("Generate Travel Plan")

if submitted:
    st.info("⏳ Generating your travel plan... Please wait.")

    # GRAPH NODES
    def get_travel_input(state):
        state["travel_input"] = {
            "destination": destination,
            "area": area,
            "duration_days": duration,
            "budget": budget,
            "travel_type": travel_type,
            "interests": interests
        }
        return state

    def analyze_travel_profile(state):
        t = state["travel_input"]
        prompt = f"""
        Analyze this trip:
        - Destination: {t['destination']} ({t['area']})
        - Duration: {t['duration_days']} days
        - Budget: ₹{t['budget']}
        - Type: {t['travel_type']}
        - Interests: {', '.join(t['interests'])}
        """
        state["travel_summary"] = llm.invoke(prompt).content
        return state

    def suggest_hotels(state):
        t = state["travel_input"]
        prompt = f"""
        Suggest 2 {t['travel_type']}-friendly hotels near {t['area']}, {t['destination']} 
        for {t['duration_days']} days under ₹{t['budget']}.
        """
        state["hotel_options"] = llm.invoke(prompt).content
        return state

    def suggest_places(state):
        t = state["travel_input"]
        prompt = f"""
        Suggest 5 must-visit places in {t['destination']} 
        based on interests: {', '.join(t['interests'])}.
        """
        state["places_to_visit"] = llm.invoke(prompt).content
        return state

    def cost_estimator(state):
        prompt = f"""
        Estimate the total cost for this trip.

        Hotels:
        {state['hotel_options']}

        Places:
        {state['places_to_visit']}
        """
        state["cost_estimate"] = llm.invoke(prompt).content
        return state

    def travel_summary(state):
        summary = f"""
        ### 📝 Trip Summary  
        {state['travel_summary']}

        ### 🏨 Recommended Hotels  
        {state['hotel_options']}

        ### 📍 Places to Visit  
        {state['places_to_visit']}

        ### 💰 Estimated Cost  
        {state['cost_estimate']}
        """
        state["summary"] = summary

        # Send email if entered
        if email:
            try:
                resend.Emails.send({
                    "from": "AI Travel Planner <onboarding@resend.dev>",
                    "to": [email],
                    "subject": "Your AI Travel Plan ✈",
                    "html": summary,
                })
                st.success(f"📧 Email sent to {email}")
            except Exception as e:
                st.error(f"❌ Email failed: {e}")

        return state

    # ==== BUILD GRAPH ====
    graph = StateGraph(dict)
    graph.add_node("input", get_travel_input)
    graph.add_node("analyze", analyze_travel_profile)
    graph.add_node("hotels", suggest_hotels)
    graph.add_node("places", suggest_places)
    graph.add_node("cost", cost_estimator)
    graph.add_node("summary", travel_summary)

    graph.set_entry_point("input")
    graph.add_edge("input", "analyze")
    graph.add_edge("analyze", "hotels")
    graph.add_edge("hotels", "places")
    graph.add_edge("places", "cost")
    graph.add_edge("cost", "summary")
    graph.set_finish_point("summary")

    app = graph.compile()
    result = app.invoke({})

    st.success("✨ Your Travel Plan is Ready!")
    st.markdown(result["summary"], unsafe_allow_html=True)
