import streamlit as st
import os
from dotenv import load_dotenv
from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.tools.duckduckgo import DuckDuckGoTools
from agno.models.google import Gemini
from agno.tools.newspaper4k import Newspaper4kTools

# Load environment variables from .env file
load_dotenv(override=True)

# Setting up Streamlit app
st.title("AI Startup Trend Analysis Agent 📈")
st.caption("Get the latest trend analysis and startup opportunities based on your topic of interest in a click!.")

# Check for API key in environment or user input
default_api_key = os.getenv("GOOGLE_API_KEY", "")

with st.sidebar:
    st.header("Configuration")
    google_api_key = st.text_input("Enter Google API Key", value=default_api_key, type="password")
    if google_api_key:
        st.success("API Key detected!")
    else:
        st.warning("No API Key found. Please add it to .env or enter here.")
    
    st.info("Tip: Update your .env file and restart the app if changes aren't reflected.")

topic = st.text_input("Enter the area of interest for your Startup:")

if st.button("Generate Analysis"):
    if not google_api_key:
        st.warning("Please enter the required API key.")
    else:
        with st.spinner("Processing your request..."):
            try:
                # Initialize Gemini model
                gemini_model = Gemini(id="gemini-flash-latest", api_key=google_api_key)

                # Define News Collector Agent
                search_tool = DuckDuckGoTools()
                news_collector = Agent(
                    name="News Collector",
                    role="Collects recent news articles and URLs on the given topic",
                    tools=[search_tool],
                    model=gemini_model,
                    instructions=[
                        "Search for the latest news articles and funding rounds related to the topic.",
                        "Provide a list of relevant article titles and their corresponding URLs.",
                        "Output should be structured to easily extract URLs for further reading."
                    ],
                    markdown=True,
                )

                # Define Summary Writer Agent
                news_tool = Newspaper4kTools(enable_read_article=True, include_summary=True)
                summary_writer = Agent(
                    name="Summary Writer",
                    role="Reads and summarizes news articles from provided URLs",
                    tools=[news_tool],
                    model=gemini_model,
                    instructions=[
                        "Use the Newspaper4k tool to browse and read the content of the articles provided in the input.",
                        "Provide concise summaries highlighting key points, technology used, and market impact.",
                        "Focus on extracting actionable information for entrepreneurs."
                    ],
                    markdown=True,
                )

                # Define Trend Analyzer Agent
                trend_analyzer = Agent(
                    name="Trend Analyzer",
                    role="Synthesizes trends and identifies startup opportunities",
                    model=gemini_model,
                    instructions=[
                        "Analyze the provided summaries to identify emerging industry trends.",
                        "Suggest specific startup opportunities or market gaps based on these trends.",
                        "Format the output into clear sections: 'Emerging Trends' and 'Startup Opportunities'."
                    ],
                    markdown=True,
                )

                # Executing the workflow
                # Step 1: Collect news
                st.write("🔍 Collecting latest news...")
                news_response: RunOutput = news_collector.run(f"Collect recent news and URLs on {topic}")
                articles = news_response.content

                # Step 2: Summarize articles
                st.write("📝 Summarizing articles...")
                summary_response: RunOutput = summary_writer.run(f"Browse and summarize these articles:\n{articles}")
                summaries = summary_response.content

                # Step 3: Analyze trends
                st.write("📊 Analyzing trends and opportunities...")
                trend_response: RunOutput = trend_analyzer.run(f"Analyze trends from these summaries:\n{summaries}")
                analysis = trend_response.content

                st.subheader("Results")
                st.markdown(analysis)

            except Exception as e:
                st.error(f"An error occurred: {e}")
else:
    st.info("Enter the topic and API keys, then click 'Generate Analysis' to start.")
