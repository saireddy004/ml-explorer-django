from django.urls import path
from . import views

app_name = 'mlapp'

urlpatterns = [
    path('', views.index, name='index'),
    path('run-ml/', views.run_ml, name='run_ml'),
]
