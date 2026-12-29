from pathlib import Path
import pickle
import pandas as pd
import streamlit as st

from dashboard.charts import (
    plot_churn_distribution,
    plot_churn_by_contract,
    plot_tenure_distribution,
    plot_monthly_charges,
    plot_model_feature_importance,
)
from dashboard.components import (
    render_header,
    render_metrics,
    render_prediction_form,
    render_at_risk_clients,
    render_model_performance,
)


ROOT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET = ROOT_DIR / "dataset" / "data.csv"
MODEL_PATH = ROOT_DIR / "models" / "best_model.pkl"

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    """Normalize common IBM Telco CSV formats without changing the source file."""
    data = data.copy()
    if data.empty:
        raise ValueError("Le fichier CSV ne contient aucune ligne de données.")
    data.columns = data.columns.str.strip()
    for column in data.select_dtypes(include="object").columns:
        data[column] = data[column].str.strip()

    if "Churn" not in data.columns:
        raise ValueError("Le fichier doit contenir une colonne « Churn ».")

    churn_values = data["Churn"].dropna().astype(str).str.lower().unique()
    if not set(churn_values).issubset({"yes", "no"}):
        raise ValueError("La colonne « Churn » doit contenir uniquement Yes et No.")
    if data["Churn"].isna().any():
        raise ValueError("La colonne « Churn » contient des valeurs manquantes.")

    data["Churn"] = data["Churn"].astype(str).str.lower().map(
        {"yes": "Oui", "no": "Non"}
    )
    for column in ("tenure", "MonthlyCharges", "TotalCharges"):
        if column in data.columns:
            data[column] = pd.to_numeric(data[column], errors="coerce")
    return data


@st.cache_resource
def load_model(model_path: str, modified_time: float):
    """Load the project model; the timestamp refreshes the cache after retraining."""
    del modified_time
    import joblib

    return joblib.load(model_path)


def load_dataset():
    uploaded_file = st.sidebar.file_uploader(
        "Importer un fichier CSV",
        type=["csv"],
    )
    if uploaded_file is not None:
        try:
            return prepare_data(pd.read_csv(uploaded_file)), None
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
            return None, str(error)

    if DEFAULT_DATASET.exists():
        try:
            return prepare_data(pd.read_csv(DEFAULT_DATASET)), None
        except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as error:
            return None, str(error)

    return None, None


def main():
    render_header()
    st.sidebar.title("Sources de données")

    data, data_error = load_dataset()
    if data_error:
        st.error(f"Impossible de lire les données : {data_error}")

    if data is None:
        st.info(
            "Aucun dataset chargé. Importez un fichier CSV depuis la barre latérale "
            "ou placez `Telco-Customer-Churn.csv` dans le dossier `dataset/`. "
            "La prédiction individuelle reste disponible si le modèle est installé."
        )
    else:
        render_metrics(data)

    overview_tab, factors_tab, prediction_tab = st.tabs(
        ["Vue d’ensemble", "Facteurs associés", "Prédiction individuelle"]
    )

    with overview_tab:
        if data is None:
            st.info("Chargez un dataset CSV pour afficher les indicateurs et graphiques.")
        else:
            left, right = st.columns(2)
            with left:
                plot_churn_distribution(data)
            with right:
                plot_churn_by_contract(data)

            left, right = st.columns(2)
            with left:
                plot_tenure_distribution(data)
            with right:
                plot_monthly_charges(data)
            if MODEL_PATH.exists():
                try:
                    risk_model = load_model(
                        str(MODEL_PATH), MODEL_PATH.stat().st_mtime
                    )
                except (
                    ImportError,
                    OSError,
                    ValueError,
                    EOFError,
                    pickle.UnpicklingError,
                ) as error:
                    st.error(f"Le classement des clients est indisponible : {error}")
                else:
                    render_at_risk_clients(data, risk_model)

    with factors_tab:
        if MODEL_PATH.exists():
            try:
                factors_model = load_model(
                    str(MODEL_PATH), MODEL_PATH.stat().st_mtime
                )
            except (
                ImportError,
                OSError,
                ValueError,
                EOFError,
                pickle.UnpicklingError,
            ) as error:
                st.error(f"Le classement des facteurs est indisponible : {error}")
            else:
                plot_model_feature_importance(factors_model)
        else:
            st.info("Le classement sera disponible après l’ajout du modèle entraîné.")
        render_model_performance(
            ROOT_DIR / "reports" / "evaluation_metrics.csv",
            ROOT_DIR / "reports" / "model_comparison.csv",
        )
        st.divider()
        if data is None:
            st.info("Chargez un dataset CSV pour explorer les facteurs associés.")
        else:
            st.subheader("Explorer les facteurs associés au churn")
            st.caption(
                "Ces comparaisons sont descriptives : elles montrent des associations "
                "dans les données, pas des relations de cause à effet."
            )
            available_columns = [
                column
                for column in (
                    "Contract",
                    "InternetService",
                    "PaymentMethod",
                    "TechSupport",
                    "OnlineSecurity",
                    "PaperlessBilling",
                )
                if column in data.columns
            ]
            if available_columns:
                selected_column = st.selectbox(
                    "Comparer le taux de churn selon",
                    available_columns,
                    format_func=lambda value: value.replace("_", " "),
                )
                rates = (
                    data.groupby(selected_column, dropna=False)["Churn"]
                    .apply(lambda values: (values == "Oui").mean() * 100)
                    .sort_values(ascending=False)
                    .rename("Taux de churn (%)")
                    .reset_index()
                )
                rates["Taux de churn (%)"] = rates["Taux de churn (%)"].round(1)
                st.bar_chart(rates, x=selected_column, y="Taux de churn (%)")
                st.dataframe(rates, width="stretch", hide_index=True)
            else:
                st.warning(
                    "Aucune colonne de service ou de contrat exploitable "
                    "n’a été trouvée dans le CSV."
                )

    with prediction_tab:
        st.subheader("Estimer le risque pour un client")
        if not MODEL_PATH.exists():
            st.info(
                "La prédiction sera disponible après l’ajout du pipeline entraîné "
                "`models/best_model.pkl` par la Personne 2."
            )
        else:
            try:
                model = load_model(
                    str(MODEL_PATH), MODEL_PATH.stat().st_mtime
                )
            except (
                ImportError,
                OSError,
                ValueError,
                EOFError,
                pickle.UnpicklingError,
            ) as error:
                st.error(f"Le modèle n’a pas pu être chargé : {error}")
            else:
                render_prediction_form(model, data)


if __name__ == "__main__":
    main()
