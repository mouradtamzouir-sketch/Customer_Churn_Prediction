    import pandas as pd
import plotly.express as px
import streamlit as st


def plot_churn_distribution(data: pd.DataFrame) -> None:
    st.subheader("Répartition du churn")
    counts = data["Churn"].value_counts().rename_axis("Churn").reset_index(name="Clients")
    figure = px.pie(
        counts,
        names="Churn",
        values="Clients",
        hole=0.55,
        color="Churn",
        color_discrete_map={"Non": "#22a06b", "Oui": "#e5484d"},
    )
    figure.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="")
    st.plotly_chart(figure, use_container_width=True)


def plot_churn_by_contract(data: pd.DataFrame) -> None:
    st.subheader("Churn selon le contrat")
    if "Contract" not in data.columns:
        st.caption("La colonne « Contract » n’est pas présente dans ce fichier.")
        return

    rates = (
        data.groupby("Contract", dropna=False)["Churn"]
        .apply(lambda values: (values == "Oui").mean() * 100)
        .rename("Taux de churn (%)")
        .reset_index()
        .sort_values("Taux de churn (%)", ascending=False)
    )
    figure = px.bar(
        rates,
        x="Contract",
        y="Taux de churn (%)",
        color="Taux de churn (%)",
        color_continuous_scale=["#9bd8bd", "#f3b562", "#e5484d"],
    )
    figure.update_layout(
        coloraxis_showscale=False,
        xaxis_title="Type de contrat",
        yaxis_title="Clients ayant résilié (%)",
        margin=dict(t=10, b=10, l=10, r=10),
    )
    st.plotly_chart(figure, use_container_width=True)


def plot_tenure_distribution(data: pd.DataFrame) -> None:
    st.subheader("Ancienneté des clients")
    if "tenure" not in data.columns:
        st.caption("La colonne « tenure » n’est pas présente dans ce fichier.")
        return

    figure = px.histogram(
        data,
        x="tenure",
        color="Churn",
        nbins=24,
        barmode="overlay",
        opacity=0.8,
        color_discrete_map={"Non": "#22a06b", "Oui": "#e5484d"},
        labels={"tenure": "Ancienneté (mois)", "count": "Nombre de clients"},
    )
    figure.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="")
    st.plotly_chart(figure, use_container_width=True)


def plot_monthly_charges(data: pd.DataFrame) -> None:
    st.subheader("Facturation mensuelle")
    if "MonthlyCharges" not in data.columns:
        st.caption("La colonne « MonthlyCharges » n’est pas présente dans ce fichier.")
        return

    figure = px.box(
        data,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        color_discrete_map={"Non": "#22a06b", "Oui": "#e5484d"},
        labels={
            "Churn": "Churn",
            "MonthlyCharges": "Facturation mensuelle",
        },
    )
    figure.update_layout(margin=dict(t=10, b=10, l=10, r=10), legend_title_text="")
    st.plotly_chart(figure, use_container_width=True)