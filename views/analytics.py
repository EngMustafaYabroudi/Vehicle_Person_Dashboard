import streamlit as st
import json
import pandas as pd
import matplotlib.pyplot as plt
import os

LOG_FILE = "detection_logs.json"

def analytics_page():
    st.title("📊 Real Analytics Dashboard")

    # ====================
    # Load log file
    # ====================
    if not os.path.exists(LOG_FILE):
        st.warning("No analytics data available yet. Process some images or videos first!")
        return

    with open(LOG_FILE, "r") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    st.subheader("📌 Summary")
    col1, col2, col3 = st.columns(3)

    col1.metric("Total Detections", len(df))
    col2.metric("Total Persons Detected", df["count"].sum())
    col3.metric("Average per Detection", round(df["count"].mean(), 2))

    # ====================
    # Persons per Source
    # ====================
    st.subheader("📊 Persons Detected by Input Type")

    source_counts = df.groupby("source")["count"].sum()

    fig1, ax1 = plt.subplots()
    ax1.bar(source_counts.index, source_counts.values)
    ax1.set_title("Total Persons by Source Type")
    ax1.set_ylabel("Persons")
    st.pyplot(fig1)

    # ====================
    # Line chart over time
    # ====================
    st.subheader("📈 Detection Activity Over Time")

    df['timestamp'] = pd.to_datetime(df['timestamp'])

    fig2, ax2 = plt.subplots()
    ax2.plot(df["timestamp"], df["count"])
    ax2.set_title("Person Detections Timeline")
    ax2.set_ylabel("Persons")
    ax2.set_xlabel("Time")

    st.pyplot(fig2)

    # ====================
    # Pie chart
    # ====================
    st.subheader("🥧 Distribution of Detection Sources")

    fig3, ax3 = plt.subplots()
    source_dist = df["source"].value_counts()
    ax3.pie(source_dist.values, labels=source_dist.index, autopct="%1.1f%%")
    st.pyplot(fig3)

    # ====================
    # Raw data
    # ====================
    st.subheader("📄 Raw Detection Logs")
    st.dataframe(df)
