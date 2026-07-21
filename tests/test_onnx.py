from models.fashion_mnist_cnn import FashionMNISTCNN
from proxy.onnx_converter import ONNXConverter

model = FashionMNISTCNN()

converter = ONNXConverter()

onnx_path = converter.export(

    model=model,

    input_shape=(1, 1, 28, 28),

    model_name="fashion_mnist",

)

converter.verify(onnx_path)

print()

print("ONNX conversion successful!")

print("Saved at:", onnx_path)