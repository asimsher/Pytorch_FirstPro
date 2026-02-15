from fastapi import FastAPI, UploadFile, File, HTTPException
import io
import uvicorn
import torch
from torchvision import transforms
import torch.nn as nn
from PIL import Image
import streamlit as st


class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()

    self.first = nn.Sequential(
        nn.Conv2d(1, 16, kernel_size=3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2)
    )
    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(16 * 14 * 14, 64),
        nn.ReLU(),
        nn.Linear(64, 10)
    )
  def forward(self, x):
    x = self.first(x)
    x = self.second(x)
    return x

check_image_app = FastAPI()

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.to(device)
model.eval()


transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((28, 28)),
    transforms.ToTensor(),
])

st.title('MNIST CLASSIFIER MODEL')
st.text('Загрузить изображение с цифрой, и модель попробует ее распознать')

mnist_model = st.file_uploader('Выберите изображение', type=['png', 'jpg', 'jpeg', 'svg'])

if not mnist_model:
    st.info('Загрузите изображение')
else:
    st.image(mnist_model, caption='Загруженное изображение')

if st.button('Определите цифру'):
    try:
        image_data = mnist_model.read()
        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform(img).unsqueeze(0).to(device)

        with torch.no_grad():
            y_pred = model(img_tensor)
            pred = y_pred.argmax(dim=1).item()
        st.success(f'Модель думает, что это цифрa: {pred}')

    except Exception as e:
        st.exception(f'Error {str(e)}')


