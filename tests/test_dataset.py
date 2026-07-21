from datasets.fashion_mnist import FashionMNISTLoader

loader = FashionMNISTLoader(
    batch_size=64,
    num_clients=3,
    client_id=0,
)

train_loader, test_loader = loader.load()

print(len(train_loader.dataset))
print(len(test_loader.dataset))

images, labels = next(iter(train_loader))

print(images.shape)
print(labels.shape)