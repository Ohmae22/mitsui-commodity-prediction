# GitHub Setup Guide

Complete instructions for pushing this project to GitHub.

## 🎯 Overview

This guide will help you:
1. Create a new GitHub repository
2. Push your code to GitHub
3. Set up proper documentation
4. Make your repository professional

**Estimated time**: 10-15 minutes

---

## 📋 Prerequisites

- [ ] GitHub account (create at [github.com](https://github.com))
- [ ] Git installed on your computer
- [ ] Basic familiarity with command line

### Check Git Installation

```bash
git --version
```

If not installed, download from: https://git-scm.com/downloads

---

## 🚀 Method 1: Automated Setup (Easiest)

### Step 1: Run the Setup Script

```bash
# Navigate to your project directory
cd /path/to/your/project

# Run the setup script
bash setup_git.sh
```

The script will:
- Initialize git repository
- Stage all files
- Create initial commit
- Provide next step instructions

### Step 2: Create GitHub Repository

Go to: https://github.com/new

**Settings:**
- Repository name: `mitsui-commodity-prediction`
- Description: `Production-ready ML solution for MITSUI Commodity Prediction Challenge`
- Visibility: **Public** (recommended) or Private
- **DO NOT** check:
  - ❌ Add a README file
  - ❌ Add .gitignore
  - ❌ Choose a license

Click **"Create repository"**

### Step 3: Connect and Push

```bash
# Replace 'yourusername' with your GitHub username
git remote add origin https://github.com/yourusername/mitsui-commodity-prediction.git
git branch -M main
git push -u origin main
```

### Step 4: Update README

```bash
# Rename GitHub-specific README
mv README_GITHUB.md README.md

# Update the username in README.md
# Open README.md and replace all 'yourusername' with your actual username

# Commit and push
git add README.md
git commit -m "Update README with correct GitHub username"
git push
```

**Done!** 🎉

---

## 🛠️ Method 2: Manual Setup (Step-by-Step)

### Step 1: Initialize Git Repository

```bash
# Navigate to project directory
cd /path/to/your/project

# Initialize git
git init

# Check status
git status
```

### Step 2: Stage Files

```bash
# Add all files
git add .

# Check what will be committed
git status
```

### Step 3: Create Initial Commit

```bash
git commit -m "Initial commit: MITSUI Commodity Prediction solution

- Complete ensemble ML solution
- 1550+ engineered features
- Comprehensive documentation
- Production-ready code
"
```

### Step 4: Create GitHub Repository

1. Go to: https://github.com/new
2. Fill in details:
   - **Name**: `mitsui-commodity-prediction`
   - **Description**: `ML solution for MITSUI Commodity Prediction Challenge`
   - **Visibility**: Public
3. Don't initialize with README, .gitignore, or license
4. Click "Create repository"

### Step 5: Connect to GitHub

```bash
# Add remote (replace 'yourusername')
git remote add origin https://github.com/yourusername/mitsui-commodity-prediction.git

# Verify remote
git remote -v

# Rename branch to main (if needed)
git branch -M main
```

### Step 6: Push to GitHub

```bash
# Push to GitHub
git push -u origin main

# You may be prompted for authentication
# Use personal access token, not password
```

### Step 7: Update Documentation

```bash
# Rename and update README
mv README_GITHUB.md README.md

# Edit README.md and replace 'yourusername' with your GitHub username
# Use your preferred text editor

# Commit changes
git add README.md
git commit -m "Update README with GitHub username"
git push
```

---

## 🔐 Authentication Setup

### Option 1: Personal Access Token (Recommended)

1. Go to: https://github.com/settings/tokens
2. Click "Generate new token (classic)"
3. Give it a name: "MITSUI Project"
4. Select scopes: `repo` (all sub-options)
5. Click "Generate token"
6. **SAVE THE TOKEN** (you won't see it again!)

When pushing, use:
- Username: your GitHub username
- Password: the personal access token (not your GitHub password)

### Option 2: SSH Key

```bash
# Generate SSH key (if you don't have one)
ssh-keygen -t ed25519 -C "your_email@example.com"

# Start SSH agent
eval "$(ssh-agent -s)"

# Add key
ssh-add ~/.ssh/id_ed25519

# Copy public key
cat ~/.ssh/id_ed25519.pub
# Copy the output
```

Add to GitHub:
1. Go to: https://github.com/settings/keys
2. Click "New SSH key"
3. Paste your public key
4. Click "Add SSH key"

Use SSH URL instead:
```bash
git remote set-url origin git@github.com:yourusername/mitsui-commodity-prediction.git
```

---

## 📝 Repository Setup Checklist

After pushing, set up your repository properly:

### On GitHub Website

- [ ] Add repository topics (tags):
  - `machine-learning`
  - `kaggle`
  - `time-series`
  - `ensemble-learning`
  - `commodity-prediction`
  - `python`

- [ ] Update repository description

- [ ] Add website URL (if you have documentation site)

- [ ] Enable Issues (Settings → Features)

- [ ] Set up branch protection (Settings → Branches):
  - Require pull request reviews
  - Require status checks

- [ ] Add repository social preview image (Settings → General):
  - Upload a relevant image (1280x640px)

---

## 🏷️ Adding Tags/Releases

Create a release for your initial version:

```bash
# Create and push a tag
git tag -a v1.0.0 -m "Initial release - Competition ready solution"
git push origin v1.0.0
```

Then on GitHub:
1. Go to "Releases"
2. Click "Create a new release"
3. Select tag: `v1.0.0`
4. Release title: "v1.0.0 - Initial Competition Solution"
5. Description:
```markdown
## MITSUI Commodity Prediction Challenge Solution v1.0.0

**Competition-Ready Submission**

### Features
- ✅ Ensemble ML model (LightGBM, XGBoost, Ridge, RF)
- ✅ 1550+ engineered features
- ✅ Optimized for Spearman correlation metric
- ✅ Comprehensive documentation
- ✅ Expected score: 0.25-0.35

### Quick Start
1. Copy `mitsui_commodity_submission.py`
2. Paste into Kaggle notebook
3. Submit!

See [QUICK_START.md](QUICK_START.md) for details.
```

---

## 📊 Optional: Add GitHub Actions

Create `.github/workflows/test.yml` for CI/CD:

```yaml
name: Tests

on: [push, pull_request]

jobs:
  test:
    runs-on: ubuntu-latest
    
    steps:
    - uses: actions/checkout@v2
    
    - name: Set up Python
      uses: actions/setup-python@v2
      with:
        python-version: '3.9'
    
    - name: Install dependencies
      run: |
        pip install -r requirements.txt
    
    - name: Lint with flake8
      run: |
        pip install flake8
        flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics
```

---

## 🔄 Ongoing Git Workflow

### Making Changes

```bash
# Check current status
git status

# Stage changes
git add .

# Or stage specific files
git add filename.py

# Commit with descriptive message
git commit -m "Add feature X" -m "Detailed description of changes"

# Push to GitHub
git push
```

### Common Commands

```bash
# View commit history
git log --oneline

# Create new branch
git checkout -b feature/new-feature

# Switch branches
git checkout main

# Merge branches
git merge feature/new-feature

# Pull latest changes
git pull origin main

# View differences
git diff
```

---

## 📚 Best Practices

### Commit Messages

Good commit messages:
```
✓ "Add momentum features to feature engineering"
✓ "Fix memory leak in rolling window calculation"
✓ "Update README with performance benchmarks"
```

Bad commit messages:
```
✗ "Update"
✗ "Fix stuff"
✗ "Changes"
```

### Commit Frequency

- Commit often (every logical change)
- Each commit should be a complete thought
- Don't commit broken code to main branch

### Branch Strategy

For solo projects:
- `main` - production-ready code
- `dev` - development branch
- `feature/*` - feature branches

---

## 🐛 Troubleshooting

### Issue: "Authentication Failed"

**Solution**: Use personal access token, not password
1. Generate token at: https://github.com/settings/tokens
2. Use token as password when prompted

### Issue: "Remote Already Exists"

```bash
# Remove existing remote
git remote remove origin

# Add correct remote
git remote add origin https://github.com/yourusername/repo.git
```

### Issue: "Push Rejected"

```bash
# Pull first, then push
git pull origin main --rebase
git push origin main
```

### Issue: "Large Files"

If you accidentally committed large files:

```bash
# Remove from git but keep locally
git rm --cached large_file.csv

# Add to .gitignore
echo "large_file.csv" >> .gitignore

# Commit
git commit -m "Remove large file from git"
```

---

## 📞 Help & Resources

### Git Resources
- [Git Documentation](https://git-scm.com/doc)
- [GitHub Guides](https://guides.github.com/)
- [Git Cheat Sheet](https://education.github.com/git-cheat-sheet-education.pdf)

### GitHub Help
- [GitHub Help](https://help.github.com/)
- [GitHub Community](https://github.community/)

---

## ✅ Final Checklist

Before sharing your repository:

- [ ] All sensitive data removed (API keys, passwords, etc.)
- [ ] .gitignore properly configured
- [ ] README.md updated with your GitHub username
- [ ] LICENSE file included
- [ ] Documentation is clear and complete
- [ ] Code is clean and commented
- [ ] Repository description and topics added
- [ ] Release/tag created (optional but recommended)

---

## 🎉 Success!

Your project is now on GitHub! 

**Share your repository:**
```
https://github.com/yourusername/mitsui-commodity-prediction
```

**Next steps:**
1. Share with the Kaggle community
2. Add to your portfolio
3. Continue improving the solution
4. Help others by answering issues

---

**Good luck with your competition submission!** 🚀

*Remember to star the repository if you found it useful!* ⭐
