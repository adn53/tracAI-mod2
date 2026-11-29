import io
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

from model import LogisticRegression


BASE_DIR = Path(__file__).resolve().parent

app = FastAPI(title="MNIST Classifier")

MAX_UPLOAD_SIZE = 5 * 1024 * 1024
MAX_IMAGE_DIMENSION = 4096

model = LogisticRegression(
    input_dim=28 * 28,
    output_dim=10,
    hidden_layers=[128, 64],
    dropout_rate=0.2,
)
model.load_state_dict(torch.load(BASE_DIR / "model.pt", map_location="cpu"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,)),
])


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    contents = await file.read(MAX_UPLOAD_SIZE + 1)
    await file.close()
    if len(contents) > MAX_UPLOAD_SIZE:
        raise HTTPException(status_code=413, detail="Image file must be 5 MB or smaller")

    try:
        image = Image.open(io.BytesIO(contents))
        if image.width > MAX_IMAGE_DIMENSION or image.height > MAX_IMAGE_DIMENSION:
            raise HTTPException(
                status_code=400,
                detail="Image dimensions must not exceed 4096x4096 pixels",
            )
        image = image.convert("L")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
        raise HTTPException(status_code=400, detail="Invalid image file")

    tensor = transform(image).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(tensor), dim=1)
        prediction = probabilities.argmax(dim=1).item()
        confidence = probabilities[0, prediction].item()

    return {"prediction": prediction, "confidence": confidence}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
