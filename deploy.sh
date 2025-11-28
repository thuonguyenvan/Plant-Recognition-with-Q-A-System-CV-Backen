#!/bin/bash
# Deploy script for Hugging Face Spaces

cd "/media/thuongnv/New Volume/Code/thuongnvv/CV_BACKEND/plantsclassify"

# Configure git to use the HF token
# NOTE: token removed for security. To deploy, configure your Hugging Face token securely
# e.g. export HF_TOKEN="hf_..." and then run:
# git remote set-url origin https://$HF_TOKEN@huggingface.co/spaces/thuonguyenvan/plantsclassify
git remote set-url origin https://huggingface.co/spaces/thuonguyenvan/plantsclassify

# Push to Hugging Face Spaces
git push origin main

echo "Deployment complete!"
echo "Your Space will be available at: https://huggingface.co/spaces/thuonguyenvan/plantsclassify"
