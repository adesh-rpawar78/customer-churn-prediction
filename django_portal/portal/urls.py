"""URL routes for Django Churn Retention Portal."""

from django.contrib import admin
from django.contrib.auth import views as auth_views
from django.urls import path

from churn_app import views

urlpatterns = [
    path("admin/", admin.site.urls),
    path(
        "login/",
        auth_views.LoginView.as_view(template_name="churn_app/login.html"),
        name="login",
    ),
    path("logout/", auth_views.LogoutView.as_view(), name="logout"),
    path("register/", views.register_view, name="register"),
    path("", views.portal_home, name="portal_home"),
]
