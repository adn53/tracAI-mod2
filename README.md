# MNIST Classifier

A PyTorch MNIST classifier with training metrics tracked in Weights & Biases and a FastAPI deployment endpoint.

## Train the model

```bash
pip install -r requirements.txt
wandb login
python train.py
```

The script saves trained weights to `model.pt`.

## Run the API locally

```bash
pip install -r requirements.txt
python app.py
```

Open `http://localhost:8000/docs` to upload an image and call `/predict/`.
The endpoint accepts image uploads up to 5 MB and 4096 pixels per side. Invalid
images receive a `400` response; uploads over the size limit receive `413`.

Example call below

```
curl -X POST http://localhost:8000/predict/ \
  -F "file=path/to/folder/test_digit_8_mnist.png"
> {"prediction":8,"confidence":0.9999905824661255}
```

```
curl -X POST http://localhost:8000/predict/ \
  -F "file=@/Users/adi/Documents/GitHub/tracAI-mod2/test_digit_4_mnist.png"
> "prediction":4,"confidence":0.9988195300102234
```

## Run with Docker

```bash
podman build -t mnist-api .
podman run --rm -p 8000:8000 mnist-api
```

The API is then available at `http://localhost:8000/docs`.

## CI/CD

On pushes to `main`, GitHub Actions runs the tests and builds and pushes the image
to GitHub Container Registry. The AWS deployment step is currently a placeholder;
configure AWS credentials and a target service such as ECS before using it to
deploy.

## W&B report

https://wandb.ai/adityananj-app-iowa-state-university/mnist-mlops/runs/xuh3ll3s (Assignment 1)
