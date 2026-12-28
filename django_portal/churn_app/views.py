from django.contrib.auth import login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.forms import UserCreationForm
from django.shortcuts import redirect, render

from src.config import BEST_MODEL_PATH
from src.database import get_recent_predictions, get_risk_summary
from src.predict import predict_customer


def register_view(request):
    if request.user.is_authenticated:
        return redirect("portal_home")

    if request.method == "POST":
        form = UserCreationForm(request.POST)
        if form.is_valid():
            login(request, form.save())
            return redirect("portal_home")
    else:
        form = UserCreationForm()

    return render(request, "churn_app/register.html", {"form": form})


@login_required
def portal_home(request):
    result = None
    error = None

    if request.method == "POST":
        if not BEST_MODEL_PATH.exists():
            error = "Model not trained yet. Run: python -m src.train --fast"
        else:
            try:
                tenure = float(request.POST.get("tenure", 6))
                monthly = float(request.POST.get("MonthlyCharges", 80))
                payload = {
                    "gender": request.POST.get("gender", "Female"),
                    "SeniorCitizen": int(request.POST.get("SeniorCitizen", 0)),
                    "Partner": request.POST.get("Partner", "No"),
                    "Dependents": request.POST.get("Dependents", "No"),
                    "tenure": tenure,
                    "PhoneService": "Yes",
                    "MultipleLines": "No",
                    "InternetService": request.POST.get("InternetService", "Fiber optic"),
                    "OnlineSecurity": request.POST.get("OnlineSecurity", "No"),
                    "OnlineBackup": "No",
                    "DeviceProtection": "No",
                    "TechSupport": request.POST.get("TechSupport", "No"),
                    "StreamingTV": "Yes",
                    "StreamingMovies": "No",
                    "Contract": request.POST.get("Contract", "Month-to-month"),
                    "PaperlessBilling": "Yes",
                    "PaymentMethod": request.POST.get("PaymentMethod", "Electronic check"),
                    "MonthlyCharges": monthly,
                    "TotalCharges": float(request.POST.get("TotalCharges", monthly * max(tenure, 1))),
                }
                result = predict_customer(
                    payload,
                    customer_id=request.POST.get("customer_id", "DJANGO-101"),
                    include_shap=True,
                    persist_to_db=True,
                )
            except Exception as exc:
                error = str(exc)

    return render(
        request,
        "churn_app/index.html",
        {
            "summary": get_risk_summary(),
            "predictions": get_recent_predictions(limit=20),
            "result": result,
            "error": error,
        },
    )
