# Overview
In this assignment, you will deploy your trained MNIST model using FastAPI and containerize the application using Docker.

This assignment continues from Assignment 1. Use the same GitHub repository and the trained model weights (model.pt) that you saved there.

## 1. Model Deployment (15 Points)
Create a FastAPI application to serve your model:
```
from fastapi import FastAPI, File, UploadFile
from PIL import Image
import torch
import torchvision.transforms as transforms
import io

app = FastAPI()

# FIXME: Load your trained model here
# Hint: use the same model class as Assignment 1 and load the weights from model.pt
model = None  # Replace with actual model loading

@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    image = Image.open(io.BytesIO(await file.read())).convert('L')  # Convert to grayscale
    # FIXME: Implement preprocessing of the image

    # FIXME: Implement model inference

    # FIXME: Return the prediction in the appropriate format

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
```
## 2. Dockerize the Deployment (10 Points)
Create a Dockerfile for your FastAPI application:
```
# FIXME: Choose an appropriate base image

WORKDIR /app

# FIXME: Copy necessary files and install dependencies

# FIXME: Set up the command to run your FastAPI application
```
## Bonus: CI/CD Pipeline (10 Points)
Create a .github/workflows/deploy.yml file for GitHub Actions:
```
name: Deploy FastAPI App

on:
  push:
    branches: [ main ]

jobs:
  deploy:
    runs-on: ubuntu-latest
    steps:
    - uses: actions/checkout@v4
    - name: Set up Python
      uses: actions/setup-python@v5
      with:
        python-version: '3.10'
    - name: Install dependencies
      run: |
        python -m pip install --upgrade pip
        pip install -r requirements.txt
    - name: Run tests
      run: pytest
    # FIXME: Add steps to build and push Docker image
    # FIXME: Add steps to deploy your application (e.g., to Heroku or AWS)
```

## Additional Notes
For the FastAPI deployment, consider adding error handling and input validation.
In the Dockerfile, you might need to adjust the Python version or add additional system dependencies.
For the CI/CD bonus, customize the GitHub Actions workflow to fit your specific deployment needs.
## Submission (5 Points)
Submit your GitHub repository (the same one from Assignment 1) with your code, Dockerfile, and necessary scripts, including the model.pt file that the container loads.

Include a comprehensive README.md with:

- Project overview
- Instructions for running the code locally
- Instructions for building and running the Docker container
- URL for the wandb report