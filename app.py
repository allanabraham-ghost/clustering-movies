import streamlit as st
import pandas as pd
import os

# Set up browser tab properties
st.set_page_config(page_title="Movie Clusters", layout="wide", page_icon="🎬")

# App Header
st.title("🎬 Movie Similarity Explorer")
st.write(
    "This web page displays movies grouped into mathematical clusters based on similarities in their text plot descriptions.")
st.markdown("---")

# Verify that the backend script was run first
if not os.path.exists('clustered_movies.csv'):
    st.error("⚠️ Data file not found. Please right-click and run 'clustering.py' first to generate your clusters.")
else:
    # Load the clustered dataset generated from your local Kaggle files
    df = pd.read_csv('clustered_movies.csv')

    # Sidebar control panel
    st.sidebar.header("🎯 Filter Panel")
    unique_clusters = sorted(df['Cluster'].unique())

    # Dropdown selector for your clusters
    selected_cluster = st.sidebar.selectbox(
        "Select a Cluster Group:",
        options=unique_clusters,
        format_func=lambda x: f"Group {x + 1}"
    )

    # Filter data based on user dropdown selection
    filtered_df = df[df['Cluster'] == selected_cluster]

    # KPI Display block
    st.metric(label="Total Movies Found in This Group", value=len(filtered_df))

    # Interactive Data Table view
    # (Note: 'Genre' was removed here to prevent crashes, as it requires complex JSON parsing in the raw Kaggle file)
    st.subheader(f"📋 Displaying Results for Group {selected_cluster + 1}")
    st.dataframe(
        filtered_df[['Title', 'IMDB_Rating', 'Description']],
        use_container_width=True,
        column_config={
            "Title": st.column_config.TextColumn("Movie Title", width="medium"),
            "Description": st.column_config.TextColumn("Plot Overview", width="large"),
            "IMDB_Rating": st.column_config.NumberColumn("Average Score / Rating", format="%.1f")
        }
    )