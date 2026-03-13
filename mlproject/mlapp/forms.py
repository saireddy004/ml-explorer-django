from django import forms

# ─── Algorithm choices ────────────────────────────────────────
ALGORITHM_CHOICES = [
    ('',                    '-- Select an Algorithm --'),
    ('linear_regression',   'Linear Regression'),
    ('logistic_regression', 'Logistic Regression'),
    ('decision_tree',       'Decision Tree'),
    ('random_forest',       'Random Forest'),
    ('knn',                 'K-Nearest Neighbors (KNN)'),
    ('naive_bayes',         'Naive Bayes'),
    ('svm',                 'Support Vector Machine (SVM)'),
]


class AlgorithmSelectForm(forms.Form):
    """
    Main form rendered on the home page.
    Users pick an algorithm and optionally tweak its hyper-parameters.
    """
    algorithm = forms.ChoiceField(
        choices=ALGORITHM_CHOICES,
        widget=forms.Select(attrs={
            'class': 'form-select',
            'id':    'algorithm-select',
        }),
        label='Choose Algorithm',
    )

    # ── Linear Regression params ──────────────────────────────
    lr_fit_intercept = forms.BooleanField(
        required=False,
        initial=True,
        label='Fit Intercept',
        widget=forms.CheckboxInput(attrs={'class': 'form-check-input'}),
    )

    # ── Logistic Regression params ────────────────────────────
    log_C = forms.FloatField(
        required=False,
        initial=1.0,
        min_value=0.01,
        max_value=100,
        label='Regularisation C',
        widget=forms.NumberInput(attrs={'class': 'form-control', 'step': '0.1'}),
    )

    # ── Decision Tree params ──────────────────────────────────
    dt_max_depth = forms.IntegerField(
        required=False,
        initial=3,
        min_value=1,
        max_value=20,
        label='Max Depth',
        widget=forms.NumberInput(attrs={'class': 'form-control'}),
    )

    # ── Random Forest params ──────────────────────────────────
    rf_n_estimators = forms.IntegerField(
        required=False,
        initial=100,
        min_value=10,
        max_value=500,
        label='Number of Trees',
        widget=forms.NumberInput(attrs={'class': 'form-control'}),
    )

    # ── KNN params ────────────────────────────────────────────
    knn_k = forms.IntegerField(
        required=False,
        initial=5,
        min_value=1,
        max_value=30,
        label='K (Neighbours)',
        widget=forms.NumberInput(attrs={'class': 'form-control'}),
    )

    # ── SVM params ────────────────────────────────────────────
    svm_kernel = forms.ChoiceField(
        required=False,
        choices=[('rbf','RBF'), ('linear','Linear'), ('poly','Poly')],
        label='Kernel',
        widget=forms.Select(attrs={'class': 'form-select'}),
    )
