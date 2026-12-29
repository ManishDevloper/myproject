# Configuring the model directory

The API reads its model directory from `MODEL_DIR` in the project-root `.env`
file. The included `.env` points to the existing `model_assest` folder:

```dotenv
MODEL_DIR=model_assest
```

Change the value when your model files are stored elsewhere. Relative paths are
resolved from the directory containing `app.py`; absolute paths are also
supported. For example, on Windows:

```dotenv
MODEL_DIR="C:\models\food-delivery"
```

The directory must contain all three files:

- `delivery_time_regressor.joblib`
- `late_order_classifier.joblib`
- `model_metadata.joblib`

An operating-system environment variable named `MODEL_DIR`, if set, takes
precedence over the `.env` value.

The serialized models were saved with scikit-learn 1.6.1, so keep that version
in the deployment environment. `requirements.txt` pins it, and `.python-version`
selects Python 3.13 for Render deployments. If Render has a `PYTHON_VERSION`
environment variable set, update it to a Python 3.13 release or remove it so
Render uses `.python-version`.

Install the required packages from the project directory:

```powershell
python -m pip install -r requirements.txt
```

Start the API from the project directory with:

```powershell
python -m uvicorn app:app --reload
```

After changing the model directory, restart the API so it loads the models from
the new location. The interactive API documentation is available at
`http://127.0.0.1:8000/docs`.
