"""
views.py
────────
Two views:
  • index  – renders the landing page with the algorithm selector form
  • result – called via AJAX POST; trains the model and returns JSON

The result view returns JSON so JavaScript can update the page
without a full reload, giving a more interactive feel.
"""

import json
import traceback
from django.shortcuts    import render
from django.http         import JsonResponse
from django.views.decorators.csrf import csrf_exempt   # only for demo; see note below

from .forms        import AlgorithmSelectForm
from .ml_algorithms import run_algorithm

# ── Algorithm metadata shown in the info cards ────────────────────────────────
ALGORITHM_INFO = {
    'linear_regression': {
        'icon':  '📈',
        'color': 'primary',
        'type':  'Regression',
        'tip':   'Works best when the relationship between features and target is roughly linear.',
    },
    'logistic_regression': {
        'icon':  '🔀',
        'color': 'success',
        'type':  'Classification',
        'tip':   'Good baseline for binary/multi-class problems. Fast and interpretable.',
    },
    'decision_tree': {
        'icon':  '🌳',
        'color': 'warning',
        'type':  'Classification / Regression',
        'tip':   'Very interpretable — you can print the tree rules. Watch out for over-fitting.',
    },
    'random_forest': {
        'icon':  '🌲',
        'color': 'success',
        'type':  'Classification / Regression',
        'tip':   'Ensemble of trees → lower variance. Usually a great out-of-the-box model.',
    },
    'knn': {
        'icon':  '🔍',
        'color': 'info',
        'type':  'Classification / Regression',
        'tip':   'No training phase — stores all data. Slow at prediction time on large datasets.',
    },
    'naive_bayes': {
        'icon':  '📧',
        'color': 'secondary',
        'type':  'Classification',
        'tip':   'Outstanding for text classification. Assumes feature independence.',
    },
    'svm': {
        'icon':  '⚡',
        'color': 'danger',
        'type':  'Classification / Regression',
        'tip':   'Finds the widest margin hyperplane. Powerful for high-dimensional data.',
    },
}


def index(request):
    """Render the main page with the algorithm selection form."""
    form = AlgorithmSelectForm()
    context = {
        'form':           form,
        'algorithm_info': ALGORITHM_INFO,
    }
    return render(request, 'mlapp/index.html', context)


@csrf_exempt   # NOTE: remove in production — use Django's CSRF token instead
def run_ml(request):
    """
    POST endpoint called by JavaScript.
    Returns JSON:
      {
        success: bool,
        algorithm: str,
        dataset: str,
        description: str,
        metrics: {key: value, ...},
        chart: "<base64 PNG>",
        table_headers: [...],
        table_rows: [...],
        chart_caption: str,
        extra_text: str (optional),
        extra_label: str (optional),
      }
    """
    if request.method != 'POST':
        return JsonResponse({'success': False, 'error': 'POST required'}, status=405)

    try:
        body      = json.loads(request.body)
        algorithm = body.get('algorithm', '')
        params    = {k: v for k, v in body.items() if k != 'algorithm'}

        if not algorithm:
            return JsonResponse({'success': False, 'error': 'No algorithm selected'})

        result = run_algorithm(algorithm, params)
        result['success'] = True
        return JsonResponse(result)

    except Exception as exc:  # noqa: BLE001
        # Return the traceback so the developer can debug easily
        tb = traceback.format_exc()
        return JsonResponse({'success': False, 'error': str(exc), 'traceback': tb})
