"""
Préparation des données - Customer Churn Prediction
Responsable : Personne 1 (Data Analyst)

Ce module réalise uniquement le nettoyage et la séparation X/y.
L'encodage et la mise à l'échelle doivent être intégrés au Pipeline
scikit-learn de la Personne 2 afin d'éviter toute fuite de données.
"""
from pathlib import Path
import pandas as pd

TARGET_COLUMN = "Churn"
ID_COLUMNS = ["customerID"]

def load_data(path=None):
    """Charge le CSV. Par défaut : dataset/Telco-Customer-Churn.csv."""
    if path is None:
        path = Path(__file__).resolve().parents[1] / "dataset" / "Telco-Customer-Churn.csv"
    return pd.read_csv(path)

def clean_data(data: pd.DataFrame) -> pd.DataFrame:
    """
    Nettoie les données sans encoder les variables catégorielles.
    - Copie les données d'entrée.
    - Supprime les doublons exacts.
    - Nettoie les espaces des colonnes texte.
    - Convertit TotalCharges en numérique.
    - Remplace les 11 TotalCharges vides par 0 : ces lignes ont tenure=0,
      donc aucun mois facturé n'est enregistré.
    """
    df = data.copy()
    df = df.drop_duplicates().reset_index(drop=True)

    text_cols = df.select_dtypes(include=["object", "string"]).columns
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
        # Dans ce dataset, les valeurs vides concernent des clients avec tenure = 0.
        if "tenure" in df.columns:
            mask = df["TotalCharges"].isna() & (pd.to_numeric(df["tenure"], errors="coerce") == 0)
            df.loc[mask, "TotalCharges"] = 0.0

    # Harmonisation de la cible, sans changer les libellés Yes/No.
    if TARGET_COLUMN in df.columns:
        df[TARGET_COLUMN] = df[TARGET_COLUMN].astype("string").str.strip()

    return df

def split_features_target(data: pd.DataFrame):
    """
    Retourne X, y. customerID est exclu car c'est un identifiant,
    pas une caractéristique explicative.
    """
    if TARGET_COLUMN not in data.columns:
        raise ValueError(f"Colonne cible absente : {TARGET_COLUMN}")
    y = data[TARGET_COLUMN].copy()
    X = data.drop(columns=[TARGET_COLUMN] + [c for c in ID_COLUMNS if c in data.columns])
    return X, y

def prepare_data(path=None):
    """Fonction pratique : charge, nettoie puis retourne X, y et le dataframe nettoyé."""
    df = clean_data(load_data(path))
    X, y = split_features_target(df)
    return X, y, df

if __name__ == "__main__":
    X, y, df = prepare_data()
    print("Dimensions après nettoyage :", df.shape)
    print("Dimensions X :", X.shape)
    print("Distribution de y :")
    print(y.value_counts(dropna=False))
