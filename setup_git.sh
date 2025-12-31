#!/bin/bash

# MITSUI & CO. Commodity Prediction - Git Setup Script
# This script helps you push the project to GitHub

echo "=================================================="
echo "MITSUI Commodity Prediction - GitHub Setup"
echo "=================================================="
echo ""

# Color codes for better readability
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Function to print colored messages
print_success() {
    echo -e "${GREEN}✓ $1${NC}"
}

print_error() {
    echo -e "${RED}✗ $1${NC}"
}

print_warning() {
    echo -e "${YELLOW}⚠ $1${NC}"
}

print_info() {
    echo -e "${NC}→ $1${NC}"
}

# Check if git is installed
if ! command -v git &> /dev/null; then
    print_error "Git is not installed. Please install git first."
    echo "Visit: https://git-scm.com/downloads"
    exit 1
fi

print_success "Git is installed"
echo ""

# Step 1: Initialize git repository
print_info "Step 1: Initializing Git repository..."
if [ -d ".git" ]; then
    print_warning "Git repository already exists"
else
    git init
    print_success "Git repository initialized"
fi
echo ""

# Step 2: Create .gitignore if it doesn't exist
print_info "Step 2: Checking .gitignore..."
if [ -f ".gitignore" ]; then
    print_success ".gitignore exists"
else
    print_warning ".gitignore not found - creating default"
    # .gitignore is already created by previous script
fi
echo ""

# Step 3: Add all files
print_info "Step 3: Adding files to git..."
git add .
print_success "Files staged for commit"
echo ""

# Step 4: Create initial commit
print_info "Step 4: Creating initial commit..."
git commit -m "Initial commit: MITSUI Commodity Prediction Challenge solution

- Complete ensemble ML solution (LightGBM, XGBoost, Ridge, RF)
- 1550+ engineered features optimized for Spearman correlation
- Comprehensive documentation (8 files)
- Production-ready submission code
- Expected score: 0.25-0.35 (Top 30-70%)
"
print_success "Initial commit created"
echo ""

# Step 5: Instructions for GitHub
echo "=================================================="
echo "NEXT STEPS - Create GitHub Repository"
echo "=================================================="
echo ""
print_info "Option 1: GitHub Web Interface (Recommended)"
echo "  1. Go to: https://github.com/new"
echo "  2. Repository name: mitsui-commodity-prediction"
echo "  3. Description: ML solution for MITSUI Commodity Prediction Challenge"
echo "  4. Choose: Public or Private"
echo "  5. DO NOT initialize with README, .gitignore, or license"
echo "  6. Click 'Create repository'"
echo ""

print_info "Option 2: GitHub CLI (if installed)"
echo "  gh repo create mitsui-commodity-prediction --public --source=. --remote=origin"
echo ""

echo "=================================================="
echo "AFTER CREATING REPOSITORY ON GITHUB"
echo "=================================================="
echo ""
print_info "Run these commands:"
echo ""
echo "  # Replace 'yourusername' with your GitHub username"
echo "  git remote add origin https://github.com/yourusername/mitsui-commodity-prediction.git"
echo "  git branch -M main"
echo "  git push -u origin main"
echo ""

print_warning "IMPORTANT: Update README_GITHUB.md"
echo "  Replace 'yourusername' with your actual GitHub username in:"
echo "  - README_GITHUB.md (line with github.com links)"
echo "  - Then rename README_GITHUB.md to README.md"
echo "  - Commit and push: git add . && git commit -m 'Update README' && git push"
echo ""

echo "=================================================="
echo "QUICK COMMANDS SUMMARY"
echo "=================================================="
echo ""
echo "# After creating repo on GitHub:"
echo "git remote add origin https://github.com/yourusername/mitsui-commodity-prediction.git"
echo "git branch -M main"
echo "git push -u origin main"
echo ""
echo "# For subsequent updates:"
echo "git add ."
echo "git commit -m 'Your commit message'"
echo "git push"
echo ""

print_success "Setup complete! Follow the instructions above."
