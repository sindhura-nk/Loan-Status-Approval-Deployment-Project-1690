
import joblib
from fastapi import FastAPI, Request, Form
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
import uvicorn
import os

app = FastAPI()

app.mount("/static", StaticFiles(directory="static"), name="static")
templates = Jinja2Templates(directory="templates")

# Load model and preprocessor
pre = joblib.load("Ensemble_pipeline.joblib")
model = joblib.load("Ensemble_XGBoostmodel.joblib")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse(
        request,
        "index.html",
        {"request": request}
    )


@app.post("/predict")
async def predict(
    request: Request,

    # Numerical features
    Age: float = Form(...),
    Income: float = Form(...),
    Employee_Length: float = Form(...),
    Loan_Amount: float = Form(...),
    Interest_Rate: float = Form(...),
    Percent_Income: float = Form(...),
    Credit_History_Length: float = Form(...),

    # Categorical features
    Home_Ownership: str = Form(...),
    Loan_Intent: str = Form(...),
    Loan_Grade: str = Form(...),
    Credit_Default: str = Form(...)
):

    # Prepare input features in the same order
    # used during model training
    x = [[
        Age,
        Income,
        Employee_Length,
        Loan_Amount,
        Interest_Rate,
        Percent_Income,
        Credit_History_Length,
        Home_Ownership,
        Loan_Intent,
        Loan_Grade,
        Credit_Default
    ]]

    # Apply preprocessing
    xpre = pre.transform(x)

    # Predict
    res = model.predict(xpre)

    # Convert prediction into readable output
    if res[0] == 0:
        res_op = 'Loan Not Approved'
    elif res[0] == 1:
        res_op = 'Loan Approved'
    else:
        res_op = 'Unknown Prediction'

    # Return results
    return templates.TemplateResponse(
        request,
        "index.html",
        {
            "request": request,
            "prediction_text": res_op
        }
    )


# if __name__ == "__main__":
#     port = int(os.environ.get("PORT", 8000))
#     uvicorn.run("main:app", host="0.0.0.0", port=port)
#     #http://127.0.0.1:8000

if __name__ == "__main__":
    uvicorn.run("main:app")
