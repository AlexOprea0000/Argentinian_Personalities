from re import M
import torch 
import os
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, ConcatDataset
from PIL import Image
from dsets import ArgentinianPersonalitiesDataset
import torch.nn as nn

from torchvision import models


from torchvision import datasets, transforms
transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])
   



root_dir = r"C:\Users\Alex\Desktop\Master anul 1\FCVML\Project\train"

image_files = [
    f for f in os.listdir(root_dir)
    if f.lower().endswith((".png", ".jpg", ".jpeg"))
]

print(image_files)

maradona_ds = ArgentinianPersonalitiesDataset(root_dir + "/maradona", label=0, transform=transform)
messi_ds = ArgentinianPersonalitiesDataset(root_dir + "/messi", label=1, transform=transform)
milei_ds = ArgentinianPersonalitiesDataset(root_dir + "/javier_milei", label=2, transform=transform)
alejandro_ds = ArgentinianPersonalitiesDataset(root_dir + "/alejandro_agresti", label=3, transform=transform)
facundo_ds =ArgentinianPersonalitiesDataset(root_dir + "/facundo_arana", label=4, transform=transform)
  
combined_dataset = ConcatDataset([
    maradona_ds, messi_ds, milei_ds, alejandro_ds, facundo_ds
])

for image, label in combined_dataset:
    print("Image shape:", image.shape)
    
    print("Label:", label)
    




if __name__ == "__main__":

    
    train_loader = DataLoader(
    combined_dataset,
    batch_size=8,
    shuffle=True,
    num_workers=2
)

# Test first batch
    for images, labels in train_loader:
       print("Images:", images.shape)
       print("Labels:", labels)
       break


   model = models.resnet18(pretrained=True)

# Replace the final layer (originally 1000 classes) with 5 classes
num_ftrs = model.fc.in_features
model.fc = nn.Linear(num_ftrs, 5)  # 5 personalities

# Move to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)
