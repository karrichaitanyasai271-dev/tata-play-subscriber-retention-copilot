"""Baselines, depth sweep and tuning for Part B."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from features import add_features
from part_b_split import CATEGORICAL, NUMERIC, make_preprocessor


def show(name, y_true, pred):
    """Print accuracy, precision, recall and F1 for one model."""
    print(f"{name}: acc {accuracy_score(y_true, pred):.3f}, "
          f"prec {precision_score(y_true, pred, zero_division=0):.3f}, "
          f"rec {recall_score(y_true, pred):.3f}, "
          f"F1 {f1_score(y_true, pred):.3f}")


def main():
    subs = pd.read_csv("data/clean/subscribers.csv")
    rech = pd.read_csv("data/clean/recharges.csv")
    data = add_features(subs, rech)
    X = data[NUMERIC + CATEGORICAL]
    y = data["churned"]
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.25, stratify=y_train_full, random_state=42
    )

    # majority baseline on validation
    majority = DummyClassifier(strategy="most_frequent")
    majority.fit(X_train, y_train)
    show("majority (val)", y_val, majority.predict(X_val))

    # logistic regression baseline
    lr = Pipeline([
        ("prep", make_preprocessor(NUMERIC)),
        ("model", LogisticRegression(max_iter=1000)),
    ])
    lr.fit(X_train, y_train)
    show("logistic (val)", y_val, lr.predict(X_val))

    # unrestricted tree and default forest
    tree = Pipeline([
        ("prep", make_preprocessor(NUMERIC)),
        ("model", DecisionTreeClassifier(random_state=42)),
    ])
    tree.fit(X_train, y_train)
    print(f"tree train acc: {accuracy_score(y_train, tree.predict(X_train)):.3f}")
    show("tree (val)", y_val, tree.predict(X_val))

    forest = Pipeline([
        ("prep", make_preprocessor(NUMERIC)),
        ("model", RandomForestClassifier(random_state=42)),
    ])
    forest.fit(X_train, y_train)
    print(f"forest train acc: {accuracy_score(y_train, forest.predict(X_train)):.3f}")
    show("forest (val)", y_val, forest.predict(X_val))

    # depth sweep 1-10
    print("\ndepth sweep (tree):")
    best_depth, best_f1 = 1, 0.0
    for depth in range(1, 11):
        m = Pipeline([
            ("prep", make_preprocessor(NUMERIC)),
            ("model", DecisionTreeClassifier(max_depth=depth, random_state=42)),
        ])
        m.fit(X_train, y_train)
        train_acc = accuracy_score(y_train, m.predict(X_train))
        val_f1 = f1_score(y_val, m.predict(X_val))
        print(f"depth {depth}: train acc {train_acc:.3f}, val F1 {val_f1:.3f}")
        if val_f1 > best_f1:
            best_depth, best_f1 = depth, val_f1
    print(f"best depth: {best_depth}, val F1 {best_f1:.3f}")

    # tuning on train only, 5-fold, scoring F1
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor(NUMERIC)),
                  ("model", LogisticRegression(max_iter=1000))]),
        {"model__C": [0.01, 0.1, 1, 10, 100]},
        cv=cv, scoring="f1",
    )
    lr_grid.fit(X_train, y_train)
    print(f"\nlogistic tuning: best C={lr_grid.best_params_['model__C']}, "
          f"CV F1 {lr_grid.best_score_:.3f} (std {lr_grid.cv_results_['std_test_score'][lr_grid.best_index_]:.3f})")

    rf_grid = GridSearchCV(
        Pipeline([("prep", make_preprocessor(NUMERIC)),
                  ("model", RandomForestClassifier(random_state=42))]),
        {"model__max_depth": [4, 6, 8],
         "model__max_features": [3, 4, 5],
         "model__n_estimators": [50, 100, 150, 200, 300]},
        cv=cv, scoring="f1",
    )
    rf_grid.fit(X_train, y_train)
    print(f"forest tuning: best {rf_grid.best_params_}, "
          f"CV F1 {rf_grid.best_score_:.3f} (std {rf_grid.cv_results_['std_test_score'][rf_grid.best_index_]:.3f})")
    print(f"forest grid fits: {len(rf_grid.cv_results_['params'])} combos x 5 folds = {len(rf_grid.cv_results_['params']) * 5} fits")


if __name__ == "__main__":
    main()