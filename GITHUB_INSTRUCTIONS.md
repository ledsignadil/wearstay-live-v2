# 🐙 GitHub Repository Push Instructions — DESIGNHUB GLOBAL

> **Target Repository:** [https://github.com/ledsignadil/Designhub-](https://github.com/ledsignadil/Designhub-)  
> **Target Domain:** [https://www.wearstay.com](https://www.wearstay.com)  
> **Branch:** `main`

---

## 🚀 How to Push this Project to GitHub

### Step 1: Open Terminal in the Project Folder
```bash
# Verify git status
git status
```

### Step 2: Configure the Remote Repository
```bash
git remote set-url origin https://github.com/ledsignadil/Designhub-.git
git branch -M main
```

### Step 3: Stage, Commit and Push
```bash
git add -A
git commit -m "feat: complete DESIGNHUB GLOBAL live release with Razorpay and Vercel routing"
git push -u origin main
```

---

## 🔒 Files Protected by `.gitignore` (Never Uploaded)
* `.env` / `.env.local` / `.env.*.local`
* `node_modules/`
* `dist/`
* Private credentials or payment secrets

---

## 📦 Alternatively: Using GitHub Desktop
1. Download `wearstay-global-production.zip` from [`/api/download-project`](/api/download-project).
2. Extract the ZIP into a clean folder on your computer.
3. In **GitHub Desktop**: File -> Add Local Repository -> Select the extracted folder.
4. Set remote URL to `https://github.com/ledsignadil/Designhub-` and click **Push origin**.
