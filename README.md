# Pink Bag Price Estimator

A small web app (built with Streamlit) that estimates the price of a bag in **MAD**. You choose brand, material, size,
laptop compartment, waterproof, style, colour, number of compartments and weight capacity, and press **Predict price**.

This guide is for **Windows 10 or 11**.

## 1. What you need

- **Python 3.12 or newer, 64-bit.** Download it from <https://www.python.org/downloads/>.
  On the first screen of the installer, tick **"Add python.exe to PATH"**.
- Internet for the first installation (about 200 MB of libraries).

Check Python: open **Command Prompt** (press the Windows key, type `cmd`, press Enter) and type:

```
python --version
```

It must show `Python 3.12` or higher (tested with 3.13).

## 2. Quick start (double-click)

1. Unzip the folder: right-click the ZIP file, **Extract All**. Do not run the app from inside the ZIP.
2. Double-click **`run_app.bat`**. The first time it takes a few minutes: it creates a virtual environment (`.venv`)
   and installs the libraries.
3. Your browser opens the app at <http://localhost:8501>. If it does not open, type that address in your browser.
4. To stop the app, close the black window (or press `Ctrl + C` in it).

## 3. Manual steps (virtual environment)

Open the project folder in File Explorer, click the address bar, type `cmd` and press Enter. Then run, one line at a time:

```
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
streamlit run app.py
```

- `python -m venv .venv` creates a private folder for this project's libraries (the virtual environment).
- `activate` switches it on. You will see `(.venv)` at the start of the line.
- **PowerShell** users: use `.venv\Scripts\Activate.ps1`. If Windows says scripts are disabled, run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` and try again.
- The browser opens at <http://localhost:8501>. If Streamlit asks for an email in the window, just press Enter.
- Stop the app with `Ctrl + C`.
- Next time, you only need the `activate` line and `streamlit run app.py` (no new installation).

## 4. Using the app

Choose the bag details, press **Predict price**, and read the result card. **Download prediction details (CSV)** saves the
inputs and the price in one file.

Please read:

- The estimate is **educational**. It is not an official appraisal, a quote, or a real market price.
- The training prices were in US dollars, converted to MAD at a fixed rate of 1 USD = 9.3 MAD.
- The saved model gives the **same price for every combination** (about 762 MAD), because none of the features helped
  predict the price in the training data. The app says this on the result card.

## 5. Files

| File | What it is |
|---|---|
| `app.py` | The web app |
| `models/bag_price_best_model.joblib` | The saved, already-trained model (preprocessing + regression). It is not retrained. |
| `models/model_info.json` | Allowed input ranges, exchange rate and test scores shown in the app |
| `requirements.txt` | Exact library versions (the model needs scikit-learn 1.9.1) |
| `run_app.bat` | Windows launcher (double-click) |
| `.streamlit/config.toml` | Pink theme and Streamlit settings |
| `.gitignore` | Tells Git to skip `.venv` (only needed for GitHub) |

## 6. Troubleshooting

| Problem | What to do |
|---|---|
| `python` is not recognized, or the Microsoft Store opens | Install Python from python.org and tick "Add python.exe to PATH". Close and reopen Command Prompt. |
| `pip install` fails with "No matching distribution" | Your Python is older than 3.12 or is 32-bit. Install the 64-bit version of Python 3.12 or newer. |
| "Windows protected your PC" when opening `run_app.bat` | Click **More info**, then **Run anyway** (the file is plain text, you can open it with Notepad). |
| Windows Firewall asks about Python | Either choice is fine for using the app on your own computer. |
| "Port 8501 is already in use" | Run `streamlit run app.py --server.port 8502` and open <http://localhost:8502>. |
| "The model could not be loaded" | Check that `models\bag_price_best_model.joblib` is in the folder next to `app.py`, and that you installed the libraries with `pip install -r requirements.txt` (scikit-learn must be 1.9.1). |
| Fonts look plain | The pretty fonts load from Google Fonts. Offline, the app uses ordinary fonts and still works. |

## 7. Optional: put the app online with Streamlit Community Cloud

You need a free [GitHub](https://github.com) account and a free Streamlit Community Cloud account (sign in with GitHub).

1. On GitHub, click **New repository**. Name it, for example, `bag-price-app`, choose **Public**, and create it.
2. Click **Add file**, then **Upload files**. Drag in `app.py`, `requirements.txt`, `README.md`, `.gitignore`, the
   **`models`** folder and the **`.streamlit`** folder (not `.venv`). Click **Commit changes**.
   Check that `models/bag_price_best_model.joblib` appears in the repository.
3. Go to <https://share.streamlit.io>, sign in with GitHub, and click **Create app**, then deploy from a GitHub repository.
4. Choose your repository, the branch `main`, and the main file path `app.py`.
5. Click **Advanced settings** and choose **Python 3.13**. The Python version cannot be changed after deployment
   (you would have to delete the app and deploy it again).
6. Click **Deploy**. After a few minutes the app opens at an address like `https://your-name.streamlit.app`.
7. To change the app later, edit a file on GitHub. The online app updates by itself.
