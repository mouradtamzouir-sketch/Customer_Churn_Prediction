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
    st.plotly_chart(figure, width="stretch")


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
    rates["Taux de churn (%)"] = rates["Taux de churn (%)"].round(1)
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
    st.plotly_chart(figure, width="stretch")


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
    st.plotly_chart(figure, width="stretch")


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
    st.plotly_chart(figure, width="stretch")


def plot_model_feature_importance(model) -> None:
    st.subheader("Classement des facteurs du modèle")
    steps = getattr(model, "named_steps", {})
    preprocessor = steps.get("preprocessor")
    classifier = steps.get("classifier")
    if preprocessor is None or classifier is None:
        st.info("Le modèle ne fournit pas de pipeline exploitable pour ce classement.")
        return

    if hasattr(classifier, "feature_importances_"):
        weights = classifier.feature_importances_
        aggregation = "sum"
    elif hasattr(classifier, "coef_"):
        weights = abs(classifier.coef_).mean(axis=0)
        aggregation = "mean"
    else:
        st.info("Ce type de modèle ne fournit pas de poids de facteurs affichables.")
        return

    input_features = list(getattr(preprocessor, "feature_names_in_", []))
    try:
        transformed_features = list(preprocessor.get_feature_names_out())
    except (AttributeError, ValueError):
        st.info("Les noms de variables transformées ne sont pas disponibles.")
        return
    if len(transformed_features) != len(weights) or not input_features:
        st.info("Les poids du modèle ne correspondent pas aux variables disponibles.")
        return

    grouped_weights: dict[str, list[float]] = {}
    for transformed_name, weight in zip(transformed_features, weights):
        name = str(transformed_name).split("__", 1)[-1]
        source = next(
            (
                feature
                for feature in sorted(input_features, key=len, reverse=True)
                if name == feature or name.startswith(f"{feature}_")
            ),
            name,
        )
        grouped_weights.setdefault(source, []).append(float(weight))

    factor_weights = {
        feature: sum(values) if aggregation == "sum" else sum(values) / len(values)
        for feature, values in grouped_weights.items()
    }
    total_weight = sum(factor_weights.values())
    if not total_weight:
        st.info("Le modèle ne présente pas de poids de facteurs non nuls.")
        return

    ranked = (
        pd.DataFrame(
            {
                "Facteur": factor_weights.keys(),
                "Importance relative (%)": [
                    weight / total_weight * 100
                    for weight in factor_weights.values()
                ],
            }
        )
        .sort_values("Importance relative (%)", ascending=False)
    )
    ranked["Importance relative (%)"] = ranked["Importance relative (%)"].round(1)
    figure = px.bar(
        ranked.sort_values("Importance relative (%)"),
        x="Importance relative (%)",
        y="Facteur",
        orientation="h",
        labels={"Importance relative (%)": "Importance relative (%)"},
    )
    figure.update_layout(
        height=max(400, len(ranked) * 28),
        margin=dict(t=10, b=10, l=10, r=10),
    )
    st.plotly_chart(figure, width="stretch")
    st.caption(
        "Classement global dérivé des poids du modèle (non causal). "
        "Les facteurs catégoriels regroupent leurs modalités."
    )