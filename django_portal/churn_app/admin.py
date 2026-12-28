"""Django admin registration for retention cases."""

from django.contrib import admin

from churn_app.models import RetentionCase


@admin.register(RetentionCase)
class RetentionCaseAdmin(admin.ModelAdmin):
    list_display = ("customer_id", "risk_tier", "churn_probability", "status", "assigned_owner", "created_at")
    list_filter = ("risk_tier", "status")
    search_fields = ("customer_id", "assigned_owner", "notes")
