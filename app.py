import sys
import os
import asyncio
import pandas as pd
import streamlit as st

# Ensure we can import crawler module from root
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from crawler.graph import graph

st.set_page_config(page_title="WebCrawler Dashboard", layout="wide")

st.title("🕷️ WebCrawler Data Collection Team")
st.markdown("Enter a research query below to crawl, verify URLs, extract entities, and build a local dataset for ranking.")

query = st.text_input("Research Query", placeholder="e.g. top 10 competitive exams in India")

# Create a mapping for user-friendly node names
NODE_LABELS = {
    "intent_parser": "Parsing Intent & Generating Search Queries",
    "url_discovery": "Discovering URLs (SearXNG)",
    "url_relevance_filter": "Filtering URL Relevance",
    "web_crawler": "Crawling Pages (httpx + ScraperAPI)",
    "url_verifier": "URL Verifier (Metadata + Relevance + Dedupe)",
    "source_passthrough": "Forwarding URL-Verified Sources",
    "mongo_logger": "Persisting Raw Docs",
    "incode_structurer": "Building Structured Results"
}

async def run_pipeline(user_query: str, status_container):
    """Run the LangGraph pipeline and update the status container."""
    final_state = {}
    
    async for event in graph.astream({"user_query": user_query}, stream_mode="updates"):
        for node_name, state_update in event.items():
            # Merge updates into final_state
            final_state.update(state_update)
            
            label = NODE_LABELS.get(node_name, node_name)
            context = ""
            
            if node_name == "url_verifier" and state_update.get("url_verifier_stats"):
                stats = state_update["url_verifier_stats"]
                context = (
                    f" — Canonical pages: {stats.get('canonical_count', 0)}"
                    f" (dupes: {stats.get('duplicate_count', 0)})"
                )
                
            status_container.write(f"✅ **{label}**{context}")
            
    return final_state

if st.button("Start Data Collection", type="primary"):
    if not query.strip():
        st.warning("Please enter a query first.")
    else:
        # Before we run, check API token
        if not os.getenv("REPLICATE_API_TOKEN"):
            st.error("⚠️ **REPLICATE_API_TOKEN** environment variable is missing. Please add it to your .env file or environment.")
            st.stop()
            
        with st.status("Initializing WebCrawler Pipeline...", expanded=True) as status:
            try:
                final_results = asyncio.run(run_pipeline(query, status))
                status.update(label="Pipeline Complete!", state="complete", expanded=False)
                
            except Exception as e:
                status.update(label=f"Pipeline Failed: {e}", state="error", expanded=True)
                st.exception(e)
                st.stop()
                
        # ── Pipeline Done: Process the Data ─────────────────────
        st.success("Successfully built dataset!")
        
        # We need structured_results from the final state output
        results = final_results.get("structured_results", [])
        
        if not results:
            st.warning("No structured data was extracted. The query might have been too narrow or the sources lacked tabular facts.")
        else:
            # Flatten into a Pandas DataFrame
            rows = []
            for r in results:
                row = {
                    "Entity Name": getattr(r, "name", ""),
                    "Type": getattr(r, "entity_type", ""),
                    "Description": getattr(r, "description", "")[:100] + "..." if getattr(r, "description", "") else "",
                    "Priority": getattr(r, "priority_score", 0.0),
                }
                # Add all properties dynamically as columns
                if hasattr(r, "properties") and r.properties:
                    row.update(r.properties)
                rows.append(row)
                
            df = pd.DataFrame(rows)
            
            st.subheader("📊 Extracted Dataset")
            st.dataframe(df, use_container_width=True)
            
            # Download CSV
            csv = df.to_csv(index=False).encode('utf-8')
            st.download_button(
                label="📥 Download CSV",
                data=csv,
                file_name=f"webcrawler_dataset_{query.replace(' ', '_')[:30]}.csv",
                mime="text/csv",
            )
            
            with st.expander("Show Operation Costs"):
                cost = final_results.get("cost_summary", {})
                if cost:
                    st.json(cost)
                else:
                    st.write("No cost data recorded.")
