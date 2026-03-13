"""
ml_algorithms.py
────────────────
Contains one function per ML algorithm.
Each function:
  1. Builds / loads a small demo dataset.
  2. Trains the model.
  3. Returns a context dict consumed by the HTML template.

All datasets come from sklearn.datasets so no external files are needed.
"""

import io
import base64
import numpy as np
import matplotlib
matplotlib.use('Agg')           # Non-interactive backend — safe for Django
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

from sklearn import datasets
from sklearn.model_selection import train_test_split
from sklearn.preprocessing   import StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, classification_report,
    confusion_matrix,
)

# ── Helpers ───────────────────────────────────────────────────────────────────

def _fig_to_b64(fig) -> str:
    """Convert a Matplotlib figure to a base64-encoded PNG string."""
    buf = io.BytesIO()
    fig.savefig(buf, format='png', bbox_inches='tight', dpi=100)
    buf.seek(0)
    encoded = base64.b64encode(buf.read()).decode('utf-8')
    plt.close(fig)
    return encoded


def _style_plot(ax, title='', xlabel='', ylabel=''):
    ax.set_title(title, fontsize=14, fontweight='bold', pad=12)
    ax.set_xlabel(xlabel, fontsize=11)
    ax.set_ylabel(ylabel, fontsize=11)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)


# ── 1. LINEAR REGRESSION ─────────────────────────────────────────────────────

def run_linear_regression(fit_intercept=True):
    """Predict Boston-style housing prices using a single feature (RM)."""
    from sklearn.linear_model import LinearRegression

    # Use the diabetes dataset (well-known regression benchmark)
    X, y = datasets.load_diabetes(return_X_y=True)
    X = X[:, np.newaxis, 2]          # Use only 1 feature for easy plotting

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression(fit_intercept=fit_intercept)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)

    # Plot
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.scatter(X_test, y_test,  color='#4F8EF7', alpha=0.7, label='Actual',    s=40)
    ax.scatter(X_test, y_pred,  color='#FF6B6B', alpha=0.7, label='Predicted', s=40, marker='^')
    x_line = np.linspace(X_test.min(), X_test.max(), 200).reshape(-1, 1)
    ax.plot(x_line, model.predict(x_line), color='#222', linewidth=2, label='Regression line')
    _style_plot(ax, 'Linear Regression — Diabetes Dataset',
                'BMI feature (standardised)', 'Disease Progression')
    ax.legend()
    chart = _fig_to_b64(fig)

    # Sample table: first 10 rows
    table_rows = [
        {'actual': round(float(a), 2), 'predicted': round(float(p), 2),
         'error':  round(float(a - p), 2)}
        for a, p in zip(y_test[:10], y_pred[:10])
    ]

    return {
        'algorithm':   'Linear Regression',
        'dataset':     'Sklearn Diabetes Dataset',
        'description': (
            'Linear Regression fits a straight line through data to predict a '
            'continuous target variable. Here we predict disease progression '
            'from body-mass index.'
        ),
        'metrics': {
            'MSE':  round(mse, 4),
            'RMSE': round(float(np.sqrt(mse)), 4),
            'R²':   round(r2,  4),
            'Coefficient': round(float(model.coef_[0]), 4),
            'Intercept':   round(float(model.intercept_), 4),
        },
        'chart':      chart,
        'table_rows': table_rows,
        'table_headers': ['Actual', 'Predicted', 'Error'],
        'chart_caption': 'Scatter plot of actual vs predicted values with regression line',
    }


# ── 2. LOGISTIC REGRESSION ───────────────────────────────────────────────────

def run_logistic_regression(C=1.0):
    """Classify iris flowers (3 classes) using all 4 features."""
    from sklearn.linear_model import LogisticRegression

    iris = datasets.load_iris()
    X, y = iris.data, iris.target
    class_names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = LogisticRegression(C=C, max_iter=200, random_state=42)
    model.fit(X_train, y_train)
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    cm = confusion_matrix(y_test, y_pred)

    # Confusion matrix plot
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    im = ax.imshow(cm, interpolation='nearest', cmap='Blues')
    fig.colorbar(im)
    ax.set(xticks=range(3), yticks=range(3),
           xticklabels=class_names, yticklabels=class_names)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    thresh = cm.max() / 2.0
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black', fontsize=14)
    _style_plot(ax, 'Confusion Matrix — Logistic Regression', 'Predicted', 'Actual')
    plt.tight_layout()
    chart = _fig_to_b64(fig)

    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    table_rows = [
        {'class': cls, 'precision': round(v['precision'], 3),
         'recall': round(v['recall'], 3), 'f1': round(v['f1-score'], 3),
         'support': int(v['support'])}
        for cls, v in report.items()
        if cls in class_names
    ]

    return {
        'algorithm':   'Logistic Regression',
        'dataset':     'Iris Flower Dataset',
        'description': (
            'Logistic Regression estimates the probability that an input belongs '
            'to one of several classes. Despite its name it is a classification '
            'algorithm, not regression.'
        ),
        'metrics': {
            'Accuracy':         f'{accuracy*100:.2f}%',
            'Test samples':     len(y_test),
            'Regularisation C': C,
        },
        'chart':         chart,
        'table_rows':    table_rows,
        'table_headers': ['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
        'chart_caption': 'Confusion matrix — rows are actual, columns are predicted',
    }


# ── 3. DECISION TREE ─────────────────────────────────────────────────────────

def run_decision_tree(max_depth=3):
    """Classify breast cancer (malignant / benign) with a decision tree."""
    from sklearn.tree import DecisionTreeClassifier, export_text

    bc = datasets.load_breast_cancer()
    X, y = bc.data, bc.target
    class_names = bc.target_names           # ['malignant', 'benign']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = DecisionTreeClassifier(max_depth=max_depth, random_state=42)
    model.fit(X_train, y_train)
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Feature importance bar chart
    importances = model.feature_importances_
    top_n  = 10
    idx    = np.argsort(importances)[::-1][:top_n]
    labels = [bc.feature_names[i] for i in idx]
    vals   = importances[idx]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = plt.cm.Blues(np.linspace(0.4, 0.9, top_n))
    ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    _style_plot(ax, f'Feature Importances — Decision Tree (depth={max_depth})',
                'Importance', 'Feature')
    plt.tight_layout()
    chart = _fig_to_b64(fig)

    # Text representation of tree (first few lines)
    tree_text = export_text(model, feature_names=list(bc.feature_names), max_depth=3)

    table_rows = [
        {'feature': bc.feature_names[i], 'importance': round(float(importances[i]), 5)}
        for i in idx
    ]

    return {
        'algorithm':   'Decision Tree',
        'dataset':     'Breast Cancer Dataset',
        'description': (
            'A Decision Tree splits the data on feature thresholds to create a '
            'tree of if/else rules. Easy to interpret and visualise.'
        ),
        'metrics': {
            'Accuracy':  f'{accuracy*100:.2f}%',
            'Max Depth': max_depth,
            'Nodes':     model.tree_.node_count,
            'Leaves':    model.get_n_leaves(),
        },
        'chart':         chart,
        'table_rows':    table_rows,
        'table_headers': ['Feature', 'Importance'],
        'chart_caption': f'Top-{top_n} feature importances by Gini impurity reduction',
        'extra_text':    tree_text,
        'extra_label':   'Decision Tree Rules (first 3 levels)',
    }


# ── 4. RANDOM FOREST ─────────────────────────────────────────────────────────

def run_random_forest(n_estimators=100):
    """Classify wine quality (3 classes) with a random forest."""
    from sklearn.ensemble import RandomForestClassifier

    wine = datasets.load_wine()
    X, y = wine.data, wine.target
    class_names = wine.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    importances = model.feature_importances_
    idx    = np.argsort(importances)[::-1][:10]
    labels = [wine.feature_names[i] for i in idx]
    vals   = importances[idx]

    fig, ax = plt.subplots(figsize=(8, 4.5))
    colors = plt.cm.Greens(np.linspace(0.4, 0.9, len(idx)))
    ax.barh(labels[::-1], vals[::-1], color=colors[::-1])
    _style_plot(ax, f'Feature Importances — Random Forest ({n_estimators} trees)',
                'Importance', 'Feature')
    plt.tight_layout()
    chart = _fig_to_b64(fig)

    report = classification_report(y_test, y_pred, target_names=class_names, output_dict=True)
    table_rows = [
        {'class': cls, 'precision': round(v['precision'], 3),
         'recall': round(v['recall'], 3), 'f1': round(v['f1-score'], 3),
         'support': int(v['support'])}
        for cls, v in report.items()
        if cls in class_names
    ]

    return {
        'algorithm':   'Random Forest',
        'dataset':     'Wine Recognition Dataset',
        'description': (
            'Random Forest builds many decision trees on random subsets of data '
            'and features, then combines their votes. More robust than a single '
            'tree and rarely over-fits.'
        ),
        'metrics': {
            'Accuracy':     f'{accuracy*100:.2f}%',
            'Trees':        n_estimators,
            'Test samples': len(y_test),
            'Classes':      3,
        },
        'chart':         chart,
        'table_rows':    table_rows,
        'table_headers': ['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
        'chart_caption': 'Feature importances averaged over all trees',
    }


# ── 5. K-NEAREST NEIGHBOURS ──────────────────────────────────────────────────

def run_knn(k=5):
    """Classify digits (0-9) with KNN; also show decision boundary on 2 PCA components."""
    from sklearn.neighbors        import KNeighborsClassifier
    from sklearn.decomposition    import PCA

    digits = datasets.load_digits()
    X, y   = digits.data, digits.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # 2-D PCA projection for visualisation
    pca     = PCA(n_components=2, random_state=42)
    X_2d    = pca.fit_transform(scaler.transform(X))
    X_tr2d  = pca.transform(X_train)
    X_te2d  = pca.transform(X_test)

    fig, ax = plt.subplots(figsize=(7, 5))
    cmap = plt.cm.get_cmap('tab10', 10)
    for digit in range(10):
        mask = y_test == digit
        ax.scatter(X_te2d[mask, 0], X_te2d[mask, 1],
                   color=cmap(digit), label=str(digit), s=20, alpha=0.8)
    _style_plot(ax, f'KNN (k={k}) — Digits Dataset (PCA 2D)',
                'PCA Component 1', 'PCA Component 2')
    ax.legend(title='Digit', bbox_to_anchor=(1.01, 1), fontsize=8)
    plt.tight_layout()
    chart = _fig_to_b64(fig)

    # Per-digit accuracy
    table_rows = []
    for d in range(10):
        mask    = y_test == d
        if mask.sum() == 0:
            continue
        acc_d = accuracy_score(y_test[mask], y_pred[mask])
        table_rows.append({'digit': d, 'samples': int(mask.sum()),
                           'accuracy': f'{acc_d*100:.1f}%'})

    return {
        'algorithm':   'K-Nearest Neighbors (KNN)',
        'dataset':     'Handwritten Digits Dataset',
        'description': (
            'KNN classifies a point by majority vote of its k nearest neighbours '
            'in feature space. Simple, non-parametric, but can be slow on large '
            'datasets.'
        ),
        'metrics': {
            'Accuracy': f'{accuracy*100:.2f}%',
            'K':        k,
            'Features': X.shape[1],
            'Classes':  10,
        },
        'chart':         chart,
        'table_rows':    table_rows,
        'table_headers': ['Digit', 'Test Samples', 'Accuracy'],
        'chart_caption': 'Test-set points projected to 2 PCA dimensions, coloured by true digit',
    }


# ── 6. NAIVE BAYES ───────────────────────────────────────────────────────────

def run_naive_bayes():
    """Classify 20 newsgroups text (4 categories) with Gaussian Naive Bayes on TF-IDF."""
    from sklearn.naive_bayes   import MultinomialNB
    from sklearn.pipeline      import Pipeline
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.datasets      import fetch_20newsgroups

    categories = ['rec.sport.hockey', 'sci.space', 'talk.politics.guns', 'comp.graphics']
    train = fetch_20newsgroups(subset='train', categories=categories,
                               remove=('headers', 'footers', 'quotes'))
    test  = fetch_20newsgroups(subset='test',  categories=categories,
                               remove=('headers', 'footers', 'quotes'))

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=5000, stop_words='english')),
        ('nb',    MultinomialNB()),
    ])
    pipeline.fit(train.data, train.target)
    y_pred   = pipeline.predict(test.data)
    accuracy = accuracy_score(test.target, y_pred)

    cm = confusion_matrix(test.target, y_pred)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, cmap='Purples', interpolation='nearest')
    fig.colorbar(im)
    short_names = ['Hockey', 'Space', 'Politics', 'Graphics']
    ax.set(xticks=range(4), yticks=range(4),
           xticklabels=short_names, yticklabels=short_names)
    plt.setp(ax.get_xticklabels(), rotation=30, ha='right')
    thresh = cm.max() / 2.0
    for i in range(4):
        for j in range(4):
            ax.text(j, i, cm[i, j], ha='center', va='center',
                    color='white' if cm[i, j] > thresh else 'black', fontsize=12)
    _style_plot(ax, 'Confusion Matrix — Naive Bayes (20 Newsgroups)', 'Predicted', 'Actual')
    plt.tight_layout()
    chart = _fig_to_b64(fig)

    report = classification_report(test.target, y_pred,
                                   target_names=categories, output_dict=True)
    table_rows = [
        {'class': cls.split('.')[-1], 'precision': round(v['precision'], 3),
         'recall': round(v['recall'], 3), 'f1': round(v['f1-score'], 3),
         'support': int(v['support'])}
        for cls, v in report.items()
        if cls in categories
    ]

    return {
        'algorithm':   'Naive Bayes',
        'dataset':     '20 Newsgroups (4 categories)',
        'description': (
            'Naive Bayes assumes all features are independent given the class. '
            'Despite this naive assumption it performs remarkably well on text '
            'classification with TF-IDF features.'
        ),
        'metrics': {
            'Accuracy':       f'{accuracy*100:.2f}%',
            'Training docs':  len(train.data),
            'Test docs':      len(test.data),
            'Vocab size':     '5 000 (TF-IDF)',
        },
        'chart':         chart,
        'table_rows':    table_rows,
        'table_headers': ['Category', 'Precision', 'Recall', 'F1-Score', 'Support'],
        'chart_caption': 'Confusion matrix for 4-class newsgroup text classification',
    }


# ── 7. SUPPORT VECTOR MACHINE ────────────────────────────────────────────────

def run_svm(kernel='rbf'):
    """Classify digits with an SVM; show decision boundary on 2 features."""
    from sklearn.svm import SVC

    # Use only two features for the boundary plot
    iris = datasets.load_iris()
    X    = iris.data[:, :2]          # sepal length & width only
    y    = iris.target
    class_names = iris.target_names

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    model = SVC(kernel=kernel, C=1.0, gamma='auto', probability=True, random_state=42)
    model.fit(X_train, y_train)
    y_pred   = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    # Decision boundary mesh
    h   = 0.02
    x_min, x_max = X_train[:, 0].min() - 0.5, X_train[:, 0].max() + 0.5
    y_min, y_max = X_train[:, 1].min() - 0.5, X_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    colors_bg  = ['#AED6F1', '#A9DFBF', '#F9E79F']
    colors_pt  = ['#1A5276', '#1E8449', '#B7950B']
    cmap_bg    = mcolors.ListedColormap(colors_bg)

    fig, ax = plt.subplots(figsize=(7, 5))
    ax.contourf(xx, yy, Z, cmap=cmap_bg, alpha=0.7)
    for i, cls in enumerate(class_names):
        mask = y_test == i
        ax.scatter(X_test[mask, 0], X_test[mask, 1],
                   color=colors_pt[i], label=cls, edgecolors='k', s=50, linewidths=0.5)
    _style_plot(ax, f'SVM ({kernel} kernel) — Iris Decision Boundary',
                'Sepal Length (std)', 'Sepal Width (std)')
    ax.legend(loc='upper left')
    plt.tight_layout()
    chart = _fig_to_b64(fig)

    report = classification_report(y_test, y_pred,
                                   target_names=class_names, output_dict=True)
    table_rows = [
        {'class': cls, 'precision': round(v['precision'], 3),
         'recall': round(v['recall'], 3), 'f1': round(v['f1-score'], 3),
         'support': int(v['support'])}
        for cls, v in report.items()
        if cls in class_names
    ]

    return {
        'algorithm':   'Support Vector Machine (SVM)',
        'dataset':     'Iris Dataset (2 features for boundary plot)',
        'description': (
            f'SVM with a {kernel} kernel finds the maximum-margin hyperplane '
            'separating classes. Kernel trick projects data into higher dimensions '
            'to handle non-linear boundaries.'
        ),
        'metrics': {
            'Accuracy': f'{accuracy*100:.2f}%',
            'Kernel':   kernel,
            'SVs':      int(model.support_vectors_.shape[0]),
            'C':        1.0,
        },
        'chart':         chart,
        'table_rows':    table_rows,
        'table_headers': ['Class', 'Precision', 'Recall', 'F1-Score', 'Support'],
        'chart_caption': f'Decision boundary with {kernel} kernel on 2 Iris features',
    }


# ── Dispatcher ────────────────────────────────────────────────────────────────

def run_algorithm(algorithm: str, params: dict) -> dict:
    """
    Central dispatcher.
    Call this from your Django view with the algorithm key and a params dict.
    Returns a context dict ready to pass to the template.
    """
    dispatch = {
        'linear_regression':   lambda: run_linear_regression(
            fit_intercept=params.get('lr_fit_intercept', True)),
        'logistic_regression': lambda: run_logistic_regression(
            C=float(params.get('log_C') or 1.0)),
        'decision_tree':       lambda: run_decision_tree(
            max_depth=int(params.get('dt_max_depth') or 3)),
        'random_forest':       lambda: run_random_forest(
            n_estimators=int(params.get('rf_n_estimators') or 100)),
        'knn':                 lambda: run_knn(
            k=int(params.get('knn_k') or 5)),
        'naive_bayes':         lambda: run_naive_bayes(),
        'svm':                 lambda: run_svm(
            kernel=params.get('svm_kernel') or 'rbf'),
    }

    if algorithm not in dispatch:
        raise ValueError(f'Unknown algorithm: {algorithm}')

    return dispatch[algorithm]()
