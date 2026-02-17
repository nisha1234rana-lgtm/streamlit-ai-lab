import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# Simple Streamlit app for exploratory data analysis on the Iris dataset


def main():
    st.title("Iris Exploratory Data Analysis")

    # Load the Iris dataset from scikit-learn
    iris = load_iris()

    # Create a DataFrame with feature names and add target columns
    df_features = pd.DataFrame(data=iris.data, columns=iris.feature_names)
    df = df_features.copy()
    df["target"] = iris.target
    df["target_name"] = [iris.target_names[i] for i in iris.target]

    # Display first rows of the dataset
    st.subheader("First rows of the dataset")
    st.write(df.head())

    # Show summary statistics for numeric columns
    st.subheader("Summary statistics")
    st.write(df.describe())

    # Allow the user to select numeric columns for plotting
    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    st.subheader("Column selection")
    selected_columns = st.multiselect(
        "Select numeric columns for plots:", numeric_columns, default=numeric_columns[:2]
    )

    if not selected_columns:
        st.info("Select one or more numeric columns to display plots.")
        return

    # HISTOGRAMS: show histogram(s) for selected column(s)
    st.subheader("Histograms")
    # If multiple columns selected, create a grid of histograms
    num_plots = len(selected_columns)
    cols_per_row = 2
    rows_needed = (num_plots + cols_per_row - 1) // cols_per_row

    fig_hist, axes = plt.subplots(rows_needed, cols_per_row, figsize=(6 * cols_per_row, 4 * max(1, rows_needed)))
    axes = np.array(axes).reshape(-1)

    for idx, col_name in enumerate(selected_columns):
        ax = axes[idx]
        sns.histplot(df[col_name], kde=True, ax=ax)
        ax.set_title(f"Histogram of {col_name}")

    # Hide any unused subplots
    for j in range(idx + 1, len(axes)):
        fig_hist.delaxes(axes[j])

    st.pyplot(fig_hist)

    # SCATTER PLOT: let the user choose x and y from selected columns
    st.subheader("Scatter plot")
    x_axis = st.selectbox("X axis", selected_columns, index=0)
    y_axis = st.selectbox("Y axis", selected_columns, index=1 if len(selected_columns) > 1 else 0)

    color_by_target = st.checkbox("Color by target (species)", value=True)

    fig_scatter, ax_scatter = plt.subplots(figsize=(6, 4))
    if color_by_target:
        sns.scatterplot(data=df, x=x_axis, y=y_axis, hue="target_name", palette="deep", ax=ax_scatter)
        ax_scatter.legend(title="Species")
    else:
        sns.scatterplot(data=df, x=x_axis, y=y_axis, ax=ax_scatter)

    ax_scatter.set_title(f"Scatter: {x_axis} vs {y_axis}")
    st.pyplot(fig_scatter)


if __name__ == "__main__":
    main()
