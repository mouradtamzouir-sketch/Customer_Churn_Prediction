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
    metric_columns[1].metric("Taux de churn", f"{churn_rate:.2%}")
    metric_columns[2].metric("Clients conservés", f"{retained_count:,}")


def render_prediction_form(model) -> None:
    if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
        st.error(
            "Le pipeline doit fournir `predict_proba` et `classes_` "
            "pour afficher une probabilité de churn."
        )
        return

    classes = list(model.classes_)
    churn_class_index = next(
        (
            index
            for index, value in enumerate(classes)
            if str(value).strip().lower() == "yes"
        ),
        None,
    )
    if churn_class_index is None:
        st.error(
            "La classe positive « Yes » est introuvable dans le modèle. "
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
            "Estimer le risque", type="primary", use_container_width=True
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
    with interpretation:
        st.info(
            "Cette estimation dépend des données fournies et du modèle entraîné. "
            "Elle ne constitue pas une certitude ni une décision automatique."
        )
