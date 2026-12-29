from pathlib import Path

import pandas as pd
import streamlit as st


def render_header() -> None:
    st.title("Customer Churn Prediction")
    st.markdown(
        "### Tableau de bord d’analyse et d’estimation du risque de résiliation"
    )
    st.caption(
        "Les probabilités affichées sont des estimations du modèle, "
        "et non des certitudes."
    )


def render_metrics(data: pd.DataFrame) -> None:
    total_clients = len(data)
    churn_count = int((data["Churn"] == "Oui").sum())
    churn_rate = churn_count / total_clients if total_clients else 0
    retained_count = total_clients - churn_count

    metric_columns = st.columns(3)
    metric_columns[0].metric("Clients analysés", f"{total_clients:,}")
    metric_columns[1].metric("Taux de churn", f"{churn_rate:.1%}")
    metric_columns[2].metric("Clients conservés", f"{retained_count:,}")


def render_model_performance(
    evaluation_path: Path,
    comparison_path: Path,
) -> None:
    st.subheader("Performances du modèle")
    if not evaluation_path.exists() and not comparison_path.exists():
        st.info(
            "Les rapports de performance ne sont pas disponibles. "
            "Ajoutez les rapports d’évaluation produits par l’entraînement."
        )
        return

    if evaluation_path.exists():
        try:
            metrics = pd.read_csv(evaluation_path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Le rapport d’évaluation n’a pas pu être lu : {error}")
        else:
            if metrics.empty:
                st.warning("Le rapport d’évaluation ne contient aucune métrique.")
            else:
                metric_labels = {
                    "Accuracy": "Exactitude",
                    "Precision": "Précision",
                    "Recall": "Rappel",
                    "F1-score": "F1",
                    "ROC-AUC": "ROC-AUC",
                }
                available_metrics = [
                    name for name in metric_labels if name in metrics.columns
                ]
                if available_metrics:
                    metric_columns = st.columns(len(available_metrics))
                    for column, name in zip(metric_columns, available_metrics):
                        column.metric(
                            metric_labels[name],
                            f"{float(metrics.iloc[0][name]):.1%}",
                        )
                    st.caption(
                        "Mesures calculées sur l’ensemble de test. "
                        "Le rappel indique la part des départs détectés."
                    )

    if comparison_path.exists():
        try:
            comparison = pd.read_csv(comparison_path)
        except (OSError, pd.errors.ParserError, UnicodeDecodeError) as error:
            st.error(f"Le comparatif des modèles n’a pas pu être lu : {error}")
        else:
            if not comparison.empty:
                display_columns = {
                    "Model": "Modèle",
                    "Accuracy": "Exactitude",
                    "Precision": "Précision",
                    "Recall": "Rappel",
                    "F1-score": "F1",
                    "ROC-AUC": "ROC-AUC",
                }
                comparison = comparison.rename(
                    columns={
                        name: label
                        for name, label in display_columns.items()
                        if name in comparison.columns
                    }
                )
                percentage_columns = [
                    column
                    for column in (
                        "Exactitude",
                        "Précision",
                        "Rappel",
                        "F1",
                        "ROC-AUC",
                    )
                    if column in comparison.columns
                ]
                for column in percentage_columns:
                    comparison[column] = (comparison[column] * 100).round(1)
                st.caption("Comparaison des modèles sur l’ensemble de test (%)")
                st.dataframe(
                    comparison,
                    width="stretch",
                    hide_index=True,
                )


def _churn_class_index(model) -> int | None:
    classes = getattr(model, "classes_", None)
    if classes is None:
        return None
    return next(
        (index for index, value in enumerate(classes) if value == 1),
        None,
    )


def _model_features(data: pd.DataFrame, model) -> pd.DataFrame:
    features = data.drop(columns=["Churn", "customerID"], errors="ignore")
    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None:
        missing_features = set(expected_features) - set(features.columns)
        if missing_features:
            raise ValueError(
                "Variables manquantes : " + ", ".join(sorted(missing_features))
            )
        features = features.reindex(columns=expected_features)
    return features


def render_at_risk_clients(data: pd.DataFrame, model) -> None:
    st.subheader("Clients présentant le risque de départ le plus élevé")
    if not hasattr(model, "predict_proba"):
        st.warning("Le modèle ne fournit pas de probabilités de churn.")
        return
    churn_class_index = _churn_class_index(model)
    if churn_class_index is None:
        st.warning("La classe churn (1) n’est pas présente dans le modèle.")
        return

    try:
        probabilities = model.predict_proba(_model_features(data, model))[
            :, churn_class_index
        ]
    except (IndexError, TypeError, ValueError) as error:
        st.error(f"Le classement des clients a échoué : {error}")
        return

    customer_ids = (
        data["customerID"].astype(str)
        if "customerID" in data.columns
        else pd.Series(data.index.astype(str), index=data.index)
    )
    ranked = pd.DataFrame(
        {
            "Identifiant client": customer_ids,
            "Risque estimé (%)": probabilities * 100,
        },
        index=data.index,
    ).sort_values("Risque estimé (%)", ascending=False)
    ranked["Risque estimé (%)"] = ranked["Risque estimé (%)"].round(1)
    ranked["Niveau"] = pd.cut(
        ranked["Risque estimé (%)"],
        bins=[-float("inf"), 30, 60, float("inf")],
        labels=["Faible", "Modéré", "Élevé"],
        right=False,
    )
    st.caption(
        "Classement indicatif à partir des probabilités du modèle. "
        "Les seuils sont des repères, pas des décisions automatiques."
    )
    st.dataframe(
        ranked.head(10),
        width="stretch",
        hide_index=True,
    )


def render_prediction_form(model, data: pd.DataFrame | None = None) -> None:
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        st.error(
            "Le pipeline doit fournir `predict_proba` et `classes_` "
            "pour afficher une probabilité de churn."
        )
        return

    churn_class_index = _churn_class_index(model)
    if churn_class_index is None:
        st.error(
            "La classe positive 1 est introuvable dans le modèle. "
            "Vérifiez les libellés de la cible utilisés à l’entraînement."
        )
        return

    yes_no = ["No", "Yes"]
    no_internet = ["No", "Yes", "No internet service"]
    no_phone = ["No", "Yes", "No phone service"]
    with st.form("customer_prediction_form"):
        st.markdown("#### Profil du client")
        col1, col2, col3 = st.columns(3)
        with col1:
            gender = st.selectbox("Genre", ["Female", "Male"])
            senior_citizen = st.selectbox(
                "SeniorCitizen", [0, 1], format_func=lambda value: "Oui" if value else "Non"
            )
            partner = st.selectbox("Partner", yes_no)
            dependents = st.selectbox("Dependents", yes_no)
            tenure = st.slider("Ancienneté (mois)", 0, 72, 12)
        with col2:
            phone_service = st.selectbox("PhoneService", yes_no)
            multiple_lines = st.selectbox("MultipleLines", no_phone)
            internet_service = st.selectbox(
                "InternetService", ["DSL", "Fiber optic", "No"]
            )
            online_security = st.selectbox("OnlineSecurity", no_internet)
            online_backup = st.selectbox("OnlineBackup", no_internet)
            device_protection = st.selectbox("DeviceProtection", no_internet)
        with col3:
            tech_support = st.selectbox("TechSupport", no_internet)
            streaming_tv = st.selectbox("StreamingTV", no_internet)
            streaming_movies = st.selectbox("StreamingMovies", no_internet)
            contract = st.selectbox(
                "Contract", ["Month-to-month", "One year", "Two year"]
            )
            paperless_billing = st.selectbox("PaperlessBilling", yes_no)
            payment_method = st.selectbox(
                "PaymentMethod",
                [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ],
            )

        col4, col5 = st.columns(2)
        with col4:
            monthly_charges = st.number_input(
                "MonthlyCharges", min_value=0.0, value=70.0, step=1.0
            )
        with col5:
            total_charges = st.number_input(
                "TotalCharges", min_value=0.0, value=840.0, step=10.0
            )

        submitted = st.form_submit_button(
            "Estimer le risque", type="primary", width="stretch"
        )

    if not submitted:
        return

    customer = pd.DataFrame(
        [
            {
                "gender": gender,
                "SeniorCitizen": senior_citizen,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone_service,
                "MultipleLines": multiple_lines,
                "InternetService": internet_service,
                "OnlineSecurity": online_security,
                "OnlineBackup": online_backup,
                "DeviceProtection": device_protection,
                "TechSupport": tech_support,
                "StreamingTV": streaming_tv,
                "StreamingMovies": streaming_movies,
                "Contract": contract,
                "PaperlessBilling": paperless_billing,
                "PaymentMethod": payment_method,
                "MonthlyCharges": monthly_charges,
                "TotalCharges": total_charges,
            }
        ]
    )

    expected_features = getattr(model, "feature_names_in_", None)
    if expected_features is not None:
        missing_features = set(expected_features) - set(customer.columns)
        if missing_features:
            st.error(
                "Le formulaire ne contient pas toutes les variables attendues par "
                f"le modèle : {', '.join(sorted(missing_features))}."
            )
            return
        customer = customer.reindex(columns=expected_features)

    try:
        churn_probability = float(
            model.predict_proba(customer)[0][churn_class_index]
        )
    except (IndexError, TypeError, ValueError) as error:
        st.error(f"La prédiction a échoué : {error}")
        return

    if not 0 <= churn_probability <= 1:
        st.error("Le modèle a retourné une probabilité invalide.")
        return

    if churn_probability < 0.30:
        risk_label, color = "Faible", "green"
    elif churn_probability < 0.60:
        risk_label, color = "Modéré", "orange"
    else:
        risk_label, color = "Élevé", "red"

    st.divider()
    result, interpretation = st.columns([1, 2])
    with result:
        st.metric("Probabilité estimée de churn", f"{churn_probability:.1%}")
        st.markdown(f":{color}[**Niveau de risque : {risk_label}**]")
        st.caption(
            "Faible : moins de 30 % · Modéré : de 30 % à moins de 60 % · "
            "Élevé : 60 % ou plus."
        )
    with interpretation:
        st.info(
            "Cette estimation dépend des données fournies et du modèle entraîné. "
            "Elle ne constitue pas une certitude ni une décision automatique."
        )
        if data is not None and "Churn" in data.columns and not data.empty:
            observed_churn_rate = float((data["Churn"] == "Oui").mean())
            st.metric(
                "Taux de départ observé",
                f"{observed_churn_rate:.1%}",
                delta=(
                    f"{(churn_probability - observed_churn_rate) * 100:+.1f} "
                    "points vs moyenne"
                ),
                delta_color="inverse",
            )
        else:
            st.caption("Chargez les données clients pour comparer à leur moyenne.")

    if data is not None and not data.empty:
        _render_profile_sensitivities(
            model,
            customer,
            churn_probability,
            data,
            churn_class_index,
        )


def _render_profile_sensitivities(
    model,
    customer: pd.DataFrame,
    churn_probability: float,
    data: pd.DataFrame,
    churn_class_index: int,
) -> None:
    sensitivities = []
    for feature in customer.columns:
        if feature not in data.columns:
            continue
        values = data[feature].dropna()
        if values.empty:
            continue
        if pd.api.types.is_numeric_dtype(values):
            reference = values.median()
        else:
            modes = values.mode()
            if modes.empty:
                continue
            reference = modes.iloc[0]

        current = customer.iloc[0][feature]
        if current == reference:
            continue
        alternative = customer.copy()
        alternative.loc[alternative.index[0], feature] = reference
        try:
            alternative_probability = float(
                model.predict_proba(alternative)[0][churn_class_index]
            )
        except (IndexError, TypeError, ValueError) as error:
            st.warning(f"Analyse de sensibilité indisponible : {error}")
            return
        sensitivities.append(
            {
                "feature": feature,
                "current": current,
                "reference": reference,
                "difference": (alternative_probability - churn_probability) * 100,
            }
        )

    if not sensitivities:
        return

    sensitivities.sort(key=lambda item: abs(item["difference"]), reverse=True)
    st.markdown("#### Facteurs les plus sensibles pour ce profil")
    st.caption(
        "Variation estimée si un seul champ est remplacé par sa valeur typique "
        "dans le dataset. C’est une analyse indicative, pas une explication causale."
    )
    for item in sensitivities[:3]:
        current = item["current"]
        reference = item["reference"]
        if isinstance(current, float):
            current = f"{current:.1f}"
        if isinstance(reference, float):
            reference = f"{reference:.1f}"
        st.write(
            f"**{item['feature'].replace('_', ' ')}** : {current} → {reference} "
            f"({item['difference']:+.1f} points de risque)"
        )
