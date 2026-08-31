# 🚀 How to Deploy Your App to the Internet (For Free)

The code is now **100% deploy-ready**. All file paths are relative, dependencies are cleanly listed in `requirements.txt`, and I've added a `.gitignore` file to prevent junk files from uploading.

To impress your professor by sending them a live, clickable link to your app, follow these 3 simple steps to deploy it using **Streamlit Community Cloud** (it takes about 5 minutes and is completely free):

### Step 1: Upload your code to GitHub
1. Create a free account at [github.com](https://github.com/).
2. Create a **New Repository** (name it something like `salary-prediction-project`).
3. Upload **ALL** the files from your `employee_salary_prediction` folder directly into that repository.
   *(Make sure `app.py`, `requirements.txt`, and the `models` folder are all present in the main directory).*

### Step 2: Deploy to Streamlit Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io/) and log in using your GitHub account.
2. Click the **"New app"** button.
3. Select your `salary-prediction-project` repository from the dropdown.
4. Set the **Main file path** to: `app.py`
5. Click **Deploy!**

### Step 3: Share the Link!
Streamlit will take about 2-3 minutes to install the packages from your `requirements.txt` and launch the server. 
Once it's done, your app will be live! You will get a URL (like `https://salary-prediction-project.streamlit.app`) that you can put in your presentation slides or email to your professor.

---

*Note: The app will run entirely in the cloud, meaning anyone with the link can use the calculator without needing Python installed on their computer!*
