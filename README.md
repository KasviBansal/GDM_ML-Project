# Sumathi GDM project

This BTech project follows the earlier GDM paper’s six classifiers, five-fold randomized tuning, with- and without-OGTT comparison, and SHAP interpretation. The main model uses 20 features. SMOTENC expands each fitting set to 5,000 training rows from the 3,525-case Sumathi release. Testing uses 705 original held-out cases. The dashboard is for fictional examples and classroom demonstrations only.

## Run the dashboard on Windows

1. Extract `Sumathi_GDM_Project_With_SHAP.zip` and open the extracted `Sumathi_GDM_Project` folder.
2. Open PowerShell in that folder. Use Python 3.13 and run these commands:

   ```powershell
   py -3.13 -m pip install -r .\sumathi_dashboard\requirements.txt
   cd .\sumathi_dashboard
   py -3.13 -m streamlit run app.py
   ```

3. Open `http://localhost:8501` in your browser. Press `Ctrl+C` in PowerShell to stop the dashboard.

The dashboard uses the bundled `model.joblib`, so you can open it before running the notebook. Select **Try a profile** for a score and its SHAP contributions, or **SHAP explanations** for the global chart and a fictional example waterfall. Keep the model, chart files, and `.streamlit` folder alongside `app.py`.

## Run the full notebook

Open PowerShell in the project folder that contains the notebook. Run:

```powershell
py -3.13 -m pip install -r sumathi_requirements.txt
py -3.13 -m jupyterlab
```

Open `sumathi_gdm_project.ipynb` in JupyterLab and choose **Run → Run All Cells**. The notebook reads `sumathi.zip` as supplied and rebuilds `sumathi_dashboard`. The plots and held-out results are saved in the notebook. On macOS or Linux, use your Python 3.13 executable in place of `py -3.13` and forward slashes in paths.

## Included files

- `sumathi_gdm_project.ipynb` contains cleaning, feature engineering, training, evaluation, and dashboard export code.
- `sumathi.zip` contains the unchanged binary Excel workbook and multiclass CSV from the same public release. The workbook is the modelling source. The CSV is used for the overlap check.
- `sumathi_dashboard/` contains the Streamlit app, fitted model, chart images, theme, and dashboard dependencies.
- `sumathi_requirements.txt` contains the dependencies for the notebook and dashboard.
- `Sumathi_GDM_Project_Report.pdf` documents the methods, figures, results and deployment steps.

Dataset credit: Sumathi Santhosh, *Gestational Diabetes Mellitus (GDM Data Set)*. The original ZIP is included with a shorter filename. See the [Kaggle dataset page](https://www.kaggle.com/datasets/sumathisanthosh/gestational-diabetes-mellitus-gdm-data-set) for source information and license terms.
