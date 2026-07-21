from models.fashion_mnist_cnn import FashionMNISTCNN
import torch

model = FashionMNISTCNN()

x = torch.randn(4, 1, 28, 28)

y = model(x)

print(y.shape)