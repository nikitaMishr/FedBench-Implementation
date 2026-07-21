"""
Fashion-MNIST Dataset Loader
FedBench Reproduction
"""

from torch.utils.data import DataLoader
from torch.utils.data import Subset

from torchvision import datasets
from torchvision import transforms


class FashionMNISTLoader:

    def __init__(

        self,

        batch_size=64,

        num_clients=3,

        client_id=0,

    ):

        self.batch_size = batch_size

        self.num_clients = num_clients

        self.client_id = client_id

        self.transform = transforms.Compose(

            [

                transforms.ToTensor(),

                transforms.Normalize(

                    (0.5,),
                    (0.5,)

                ),

            ]

        )

    def load(self):

        train_dataset = datasets.FashionMNIST(

            root="./data",

            train=True,

            download=True,

            transform=self.transform,

        )

        test_dataset = datasets.FashionMNIST(

            root="./data",

            train=False,

            download=True,

            transform=self.transform,

        )

        train_subset = self.partition(train_dataset)

        train_loader = DataLoader(

            train_subset,

            batch_size=self.batch_size,

            shuffle=True,

        )

        test_loader = DataLoader(

            test_dataset,

            batch_size=self.batch_size,

            shuffle=False,

        )

        return train_loader, test_loader

    def partition(self, dataset):

        total_size = len(dataset)

        partition_size = total_size // self.num_clients

        start = self.client_id * partition_size

        end = start + partition_size

        indices = list(range(start, end))

        return Subset(dataset, indices)