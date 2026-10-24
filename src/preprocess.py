from src.dataloader import load_data
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = [
    "age",
    "studytime",            #Weekly study time
    "failures",
    "absences",             #Classes skipped
    "Medu",                 #mother's education(0=none, 1=primary, 2=5th–9th grade, 3=secondary, 4=higher education)
    "Fedu",                 #father education(same as mother's)
    "famrel",                 #family relations(1=very bad → 5=excellent)
    "freetime",               #(1=very bad → 5=excellent)
    "goout",                    #(1=very bad → 5=excellent)
    "health",                 #(1=very bad → 5=excellent)
    "schoolsup",              #Extra educational support from school
    "higher",                #wants higher education 
]
PREDICTION = "G3"

def prepare_data(df):
    X = df[TARGET].copy()
    Y = (df[PREDICTION] >= 10).astype(int)

    numerical_features = [
        "age",
        "studytime",
        "failures",
        "absences",
        "Medu",
        "Fedu",
        "famrel",
        "freetime",
        "goout",
        "health"
    ]
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_features = [
        "schoolsup",
        "higher"
    ]
    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numreical", numerical_pipeline, numerical_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    X_train, X_test, Y_train, Y_test = train_test_split(
        X,
        Y,
        test_size = 0.2,
        random_state = 42,
        stratify = Y
    )

    return X_train, X_test, Y_train, Y_test, preprocessor


if __name__ == "__main__":
    df = load_data()
    X_train, X_test, Y_train, T_test, preprocessor = prepare_data(df)
    print("Data Preprocessing Completed!")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Testing samples: {X_test.shape[0]}")
    print(f"Training features: {X_train.shape[1]}")
    print(f"Testing features: {X_test.shape[1]}")
    print("\nFeatures:")
    print(X_train.columns.tolist())
    print("\nTarget distribution:")
    print(Y_train.value_counts())
