
from dsets import ArgentinianPersonalitiesDataset
import argparse
import datetime
import os
import sys

from torchvision.transforms.v2 import CutMix, MixUp, RandomChoice
from matplotlib import pyplot
from torchvision import datasets, models, transforms

import numpy as np

from torch.utils.tensorboard import SummaryWriter

from torch.utils.data import default_collate

import torch
import torch.nn as nn
from torch.optim import SGD, Adam

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])
   


root_dir = r"C:\Users\Alex\Desktop\Master anul 1\FCVML\Project\train"
root_dir_test= r"C:\Users\Alex\Desktop\Master anul 1\FCVML\Project\test"
class TrainingApp:
    def __init__(self, sys_argv=None):

        if sys_argv is None:
            sys_argv = sys.argv[1:]

        parser = argparse.ArgumentParser(description="Training Application")
        parser.add_argument('--num-workers',
                help='Number of worker processes for background data loading',
                default=2,
                type=int,
                         )
        parser.add_argument('--batch-size',
            help='Batch size to use for training',
            default=8,
            type=int,
        )
        parser.add_argument('--epochs',
            help='Number of epochs to train for',
            default=10,
            type=int,
        )
        parser.add_argument('--tb-prefix',
            default='Univ Project',
            help="Data prefix to use for Tensorboard run. Defaults to chapter.",
        )
        self.cli_args = parser.parse_args(sys_argv)
        self.use_cuda = torch.cuda.is_available()
        self.device = torch.device("cuda" if self.use_cuda else "cpu")
        self.model = self.init_model()
        self.train_loader = self.initTrainDL()
        self.val_loader = self.initValDL()
        self.optimizer = self.initOptimizer()
      
        
    def init_model(self):
        model = models.resnet18(pretrained=True)
        num_ftrs = model.fc.in_features
        model.fc = nn.Linear(num_ftrs, 5)# Assuming 5 classes
        if torch.cuda.device_count() > 1:
            model = nn.DataParallel(self.model)
        model=model.to(self.device)

        return model

   

    def initOptimizer(self):
        return Adam(self.model.parameters(), lr=0.001)

    def initTrainDL(self):
        maradona_ds = ArgentinianPersonalitiesDataset(root_dir + "/maradona", label=0, transform=transform)
        messi_ds = ArgentinianPersonalitiesDataset(root_dir + "/messi", label=1, transform=transform)
        milei_ds = ArgentinianPersonalitiesDataset(root_dir + "/javier_milei", label=2, transform=transform)
        alejandro_ds = ArgentinianPersonalitiesDataset(root_dir + "/alejandro_agresti", label=3, transform=transform)
        facundo_ds =ArgentinianPersonalitiesDataset(root_dir + "/facundo_arana", label=4, transform=transform)
        combined_dataset = torch.utils.data.ConcatDataset([maradona_ds, messi_ds, milei_ds, alejandro_ds, facundo_ds])
        train_loader = torch.utils.data.DataLoader( 
            combined_dataset,
            batch_size=self.cli_args.batch_size,
            shuffle=True,
            num_workers=self.cli_args.num_workers,
            pin_memory=self.use_cuda,
        )
        return train_loader

    def initValDL(self):
        maradona_ds = ArgentinianPersonalitiesDataset(root_dir_test + "/maradona", label=0, transform=transform)
        messi_ds = ArgentinianPersonalitiesDataset(root_dir_test + "/messi", label=1, transform=transform)
        milei_ds = ArgentinianPersonalitiesDataset(root_dir_test + "/javier_milei", label=2, transform=transform)
        alejandro_ds = ArgentinianPersonalitiesDataset(root_dir_test + "/alejandro_agresti", label=3, transform=transform)
        facundo_ds =ArgentinianPersonalitiesDataset(root_dir_test + "/facundo_arana", label=4, transform=transform)
        combined_dataset = torch.utils.data.ConcatDataset([maradona_ds, messi_ds, milei_ds, alejandro_ds, facundo_ds])
        val_loader = torch.utils.data.DataLoader( 
            combined_dataset,
            batch_size=self.cli_args.batch_size,
            num_workers=self.cli_args.num_workers,
            pin_memory=self.use_cuda,
        )
        return val_loader

    


    def main(self):
        self.criterion = nn.CrossEntropyLoss()
        log_dir = os.path.join(
            "runs",
            f"{self.cli_args.tb_prefix}_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}",
        )
        self.writer = SummaryWriter(log_dir=log_dir)
        for epoch in range(self.cli_args.epochs):
            print(f"Epoch {epoch + 1}/{self.cli_args.epochs}")
            self.train()
            self.validate(epoch)
            
        self.writer.close()



    def train(self):

        self.model.train()
        running_loss = 0.0
        for i, (inputs, labels) in enumerate(self.train_loader):
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self.model(inputs)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()
            
            avg_loss = running_loss / 10
            print(f'Batch {i + 1}, Loss: {avg_loss:.4f}')
               
               
    
        
           

                
            
    def validate(self, epoch):
        self.model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, labels in self.val_loader:
                inputs, labels = inputs.to(self.device), labels.to(self.device)
                outputs = self.model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        print(f'Validation Accuracy: {accuracy:.2f}%')
        self.writer.add_scalar('Validation Accuracy', accuracy, epoch)


if __name__ == "__main__":
    app = TrainingApp()
    app.main()