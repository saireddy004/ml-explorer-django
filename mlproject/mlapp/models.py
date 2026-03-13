from django.db import models

# ─────────────────────────────────────────────────────────────
#  This app uses no database models — all ML runs are in-memory
#  during the request/response cycle. Django models are here as
#  a placeholder if you want to log prediction history later.
# ─────────────────────────────────────────────────────────────

class PredictionLog(models.Model):
    """Optional: stores every prediction for history / analytics."""

    ALGORITHM_CHOICES = [
        ('linear_regression',    'Linear Regression'),
        ('logistic_regression',  'Logistic Regression'),
        ('decision_tree',        'Decision Tree'),
        ('random_forest',        'Random Forest'),
        ('knn',                  'K-Nearest Neighbors'),
        ('naive_bayes',          'Naive Bayes'),
        ('svm',                  'Support Vector Machine'),
    ]

    algorithm  = models.CharField(max_length=50, choices=ALGORITHM_CHOICES)
    input_data = models.TextField(help_text='JSON-encoded input features')
    result     = models.TextField(help_text='JSON-encoded prediction output')
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ['-created_at']

    def __str__(self):
        return f'{self.algorithm} @ {self.created_at:%Y-%m-%d %H:%M}'
