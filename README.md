# 🤖 ML Explorer — Django Machine Learning Web App

A beginner-friendly Django web application that lets you interactively run,
visualise, and compare 7 classic Machine Learning algorithms — all from your
browser.

---

## 📁 Project Structure

```
ml_django_app/
│
├── requirements.txt            ← Python dependencies
│
└── mlproject/                  ← Django project root
    ├── manage.py               ← Django CLI entry-point
    │
    ├── mlproject/              ← Project configuration package
    │   ├── settings.py         ← Django settings
    │   ├── urls.py             ← Root URL router
    │   └── wsgi.py             ← WSGI gateway
    │
    ├── mlapp/                  ← Our Machine Learning app
    │   ├── models.py           ← (optional) PredictionLog model
    │   ├── forms.py            ← AlgorithmSelectForm
    │   ├── views.py            ← index + run_ml views
    │   ├── urls.py             ← App URL patterns
    │   └── ml_algorithms.py   ← All 7 ML algorithm implementations
    │
    ├── templates/mlapp/        ← HTML templates
    │   ├── base.html           ← Base layout (navbar, footer, CSS)
    │   └── index.html          ← Main interactive page
    │
    └── static/                 ← Static files (CSS/JS if you expand)
        ├── css/
        └── js/
```

---

## ⚙️ Step-by-Step Setup (VS Code / Terminal)

### 1 · Clone / copy the project

Copy the `ml_django_app/` folder anywhere on your computer, e.g.:

```
C:\Users\you\Projects\ml_django_app\   (Windows)
~/Projects/ml_django_app/              (Mac/Linux)
```

### 2 · Create a virtual environment

```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Mac / Linux
python3 -m venv venv
source venv/bin/activate
```

### 3 · Install dependencies

```bash
pip install -r requirements.txt
```

This installs Django, scikit-learn, NumPy, Pandas, and Matplotlib.

### 4 · Run database migrations

```bash
cd mlproject
python manage.py migrate
```

### 5 · Start the development server

```bash
python manage.py runserver
```

Open your browser and visit: **http://127.0.0.1:8000/**

---

## 🎮 How to Use the App

1. Open **http://127.0.0.1:8000/**
2. Click an algorithm in the left sidebar **or** choose from the dropdown.
3. Adjust the hyper-parameters using the sliders / controls that appear.
4. Click **▶ Run Algorithm**.
5. In a few seconds you'll see:
   - **Metrics** (accuracy, R², MSE, etc.)
   - **Chart** (scatter plot, confusion matrix, feature importances, decision boundary)
   - **Results table** (per-class or per-sample breakdown)
   - **Extra details** (e.g. Decision Tree rules printed as text)

---

## 🧠 Algorithms Explained

| # | Algorithm | Dataset Used | Task |
|---|-----------|-------------|------|
| 1 | **Linear Regression** | Diabetes | Predict disease progression (regression) |
| 2 | **Logistic Regression** | Iris | Classify 3 flower species |
| 3 | **Decision Tree** | Breast Cancer | Classify malignant vs benign |
| 4 | **Random Forest** | Wine | Classify 3 wine types |
| 5 | **KNN** | Handwritten Digits | Classify digits 0–9 |
| 6 | **Naive Bayes** | 20 Newsgroups | Classify news articles (text) |
| 7 | **SVM** | Iris (2 features) | Classify with decision boundary plot |

All datasets come from **scikit-learn** — no files to download.

---

## 🔧 How the Code Works

### `ml_algorithms.py` (the ML brain)

Each algorithm is one function:

```python
def run_linear_regression(fit_intercept=True):
    # 1. Load dataset
    X, y = datasets.load_diabetes(return_X_y=True)
    # 2. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(X, y, ...)
    # 3. Fit model
    model = LinearRegression(fit_intercept=fit_intercept)
    model.fit(X_train, y_train)
    # 4. Evaluate
    y_pred = model.predict(X_test)
    # 5. Build chart (Matplotlib → base64 PNG)
    fig, ax = plt.subplots(...)
    ...
    chart = _fig_to_b64(fig)
    # 6. Return context dict for the template
    return { 'metrics': {...}, 'chart': chart, 'table_rows': [...] }
```

The central `run_algorithm(algorithm, params)` dispatcher calls the right function.

### `views.py` (the Django glue)

- `index` — renders the page with the form.
- `run_ml` — receives a JSON POST, calls `run_algorithm()`, returns JSON.

### `index.html` (the frontend)

- JavaScript `fetch()` POSTs the selected algorithm + params to `/run-ml/`.
- The returned JSON is rendered into metrics cards, a chart image, and a table —
  all without a full page reload.

---

## 🎨 Making it Look Even Better

Here are ideas to take the UI further:

| Idea | How |
|------|-----|
| Dark mode toggle | Add a `data-bs-theme="dark"` toggle using Bootstrap 5.3 |
| Chart.js bar charts for metrics | Render accuracy history across multiple runs |
| Side-by-side comparison | Run two algorithms and compare metrics in a table |
| User input for prediction | Let users type feature values and get a live prediction |
| Loading skeleton | Show a grey skeleton card while the model trains |
| Database logging | Uncomment `PredictionLog` in `models.py` and save every run |
| Export results | Add a "Download CSV" button that serialises `table_rows` |
| Responsive improvements | Use Bootstrap grid breakpoints to collapse the sidebar on mobile |

---

## 🐛 Troubleshooting

| Problem | Fix |
|---------|-----|
| `ModuleNotFoundError: No module named 'django'` | Activate virtual env: `source venv/bin/activate` |
| `ModuleNotFoundError: No module named 'sklearn'` | `pip install scikit-learn` |
| Port 8000 already in use | `python manage.py runserver 8080` |
| Chart not showing | Check browser console — base64 image must be < ~5 MB |
| Naive Bayes slow first run | It downloads 20 Newsgroups (~14 MB). Wait ~30 s on first run. |

---

## 📦 Requirements

- Python 3.9+
- Internet connection for the first Naive Bayes run (downloads 20newsgroups dataset ~14 MB)
- All other datasets are bundled with scikit-learn

---

## 📄 Licence

MIT — free to use for learning and personal projects.
