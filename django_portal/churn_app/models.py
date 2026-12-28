"""Django ORM model for tracking customer retention follow-up notes."""

from django.db import models


class RetentionCase(models.Model):
    RISK_CHOICES = [
        ("High", "High"),
        ("Medium", "Medium"),
        ("Low", "Low"),
    ]

    customer_id = models.CharField(max_length=64)
    churn_probability = models.FloatField()
    risk_tier = models.CharField(max_length=16, choices=RISK_CHOICES)
    assigned_owner = models.CharField(max_length=64, default="Retention Team")
    status = models.CharField(max_length=32, default="Open")
    notes = models.TextField(blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    def __str__(self) -> str:
        return f"{self.customer_id} ({self.risk_tier} - {self.churn_probability:.2f})"
