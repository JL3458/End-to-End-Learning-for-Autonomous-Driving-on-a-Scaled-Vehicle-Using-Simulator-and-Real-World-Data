import os
import glob
import csv
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image

# ==========================================
# 1. NETWORK ARCHITECTURE (NVIDIA PilotNet)
# ==========================================
class ACENet(nn.Module):
    """
    NVIDIA PilotNet CNN Architecture:
    - 5 Convolutional layers for visual feature extraction
    - 4 Fully Connected layers mapping feature maps to single continuous output
    """
    def __init__(self):
        super(ACENet, self).__init__()
        
        # Convolutional Feature Extractor
        self.conv_layers = nn.Sequential(
            # Layer 1: 5x5 kernel, stride 2 -> Subsamples input (66x200 -> 31x98)
            nn.Conv2d(in_channels=3, out_channels=24, kernel_size=5, stride=2),
            nn.ELU(),
            
            # Layer 2: 5x5 kernel, stride 2 -> (31x98 -> 14x47)
            nn.Conv2d(in_channels=24, out_channels=36, kernel_size=5, stride=2),
            nn.ELU(),
            
            # Layer 3: 5x5 kernel, stride 2 -> (14x47 -> 5x22)
            nn.Conv2d(in_channels=36, out_channels=48, kernel_size=5, stride=2),
            nn.ELU(),
            
            # Layer 4: 3x3 kernel, stride 1 -> (5x22 -> 3x20)
            nn.Conv2d(in_channels=48, out_channels=64, kernel_size=3, stride=1),
            nn.ELU(),
            
            # Layer 5: 3x3 kernel, stride 1 -> (3x20 -> 1x18)
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=3, stride=1),
            nn.ELU(),
        )
        
        # Fully Connected Regressor
        self.fc_layers = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 1 * 18, 100),
            nn.ELU(),
            nn.Dropout(0.3),  # Prevents overfitting on straight sections
            
            nn.Linear(100, 50),
            nn.ELU(),
            nn.Dropout(0.3),
            
            nn.Linear(50, 10),
            nn.ELU(),
            
            nn.Linear(10, 1)  # Single continuous output: Steering Angle (-1.0 to 1.0)
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.fc_layers(x)
        return x


# ==========================================
# 2. DATASET & DATALOADER
# ==========================================
class DrivingDataset(Dataset):
    def __init__(self, data_dir, transform=None):
        """
        Parses driving_log.csv across all recorded sessions inside data_dir
        """
        self.data_dir = data_dir
        self.transform = transform
        self.samples = []

        # Find all driving_log.csv files inside subfolders or main folder
        log_files = glob.glob(os.path.join(data_dir, "**", "driving_log.csv"), recursive=True)
        if not log_files:
            log_files = glob.glob(os.path.join(data_dir, "driving_log.csv"))

        for log_path in log_files:
            session_folder = os.path.dirname(log_path)
            image_folder = os.path.join(session_folder, "images")

            with open(log_path, mode="r", newline="") as f:
                reader = csv.reader(f)
                header = next(reader)  # Skip header
                for row in reader:
                    if len(row) < 3:
                        continue
                    img_filename = row[1]
                    steering = float(row[2])
                    
                    full_img_path = os.path.join(image_folder, img_filename)
                    if os.path.exists(full_img_path):
                        self.samples.append((full_img_path, steering))

        print(f"[INFO] Dataset loaded {len(self.samples)} valid image-steering pairs.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
            img_path, steering = self.samples[idx]
            image = Image.open(img_path).convert("RGB")

            if self.transform:
                image = self.transform(image)

            # MAX_STEER normalization factor (scale AC EVO radians to [-1.0, 1.0])
            MAX_STEER = 8.0  
            normalized_steering = steering / MAX_STEER
            
            # Clamp between -1.0 and 1.0 to prevent outliers
            normalized_steering = max(-1.0, min(1.0, normalized_steering))

            steering_tensor = torch.tensor([normalized_steering], dtype=torch.float32)
            return image, steering_tensor


# ==========================================
# 3. TRAINING LOOP
# ==========================================
def train():
    # Parameters
    DATA_DIR = "./data_collection"  # Folder where sessions are stored
    BATCH_SIZE = 64
    EPOCHS = 25
    LEARNING_RATE = 1e-4
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] Training hardware device set to: {device}")

    # Standard Image Normalization (Scales RGB to [0, 1] and standardizes mean/std)
    data_transforms = transforms.Compose([
        transforms.ToTensor(),  # Automatically scales pixels from [0, 255] to [0.0, 1.0]
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

    # Instantiate Dataset & Split Train/Validation (80/20)
    full_dataset = DrivingDataset(data_dir=DATA_DIR, transform=data_transforms)
    
    if len(full_dataset) == 0:
        print("[ERROR] No data found! Run a data collection session first.")
        return

    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = torch.utils.data.random_split(full_dataset, [train_size, val_size])

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    # Instantiate Model, Loss Function, and Optimizer
    model = ACENet().to(device)
    criterion = nn.MSELoss()  # Mean Squared Error for continuous regression
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_val_loss = float("inf")

    print("\n[INFO] Starting Neural Network Training...")
    for epoch in range(EPOCHS):
        model.train()
        running_train_loss = 0.0

        for images, steerings in train_loader:
            images, steerings = images.to(device), steerings.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, steerings)
            loss.backward()
            optimizer.step()

            running_train_loss += loss.item() * images.size(0)

        epoch_train_loss = running_train_loss / len(train_dataset)

        # Validation Phase
        model.eval()
        running_val_loss = 0.0
        with torch.no_grad():
            for images, steerings in val_loader:
                images, steerings = images.to(device), steerings.to(device)
                outputs = model(images)
                loss = criterion(outputs, steerings)
                running_val_loss += loss.item() * images.size(0)

        epoch_val_loss = running_val_loss / len(val_dataset)

        print(f"Epoch [{epoch+1:02d}/{EPOCHS:02d}] - Train Loss (MSE): {epoch_train_loss:.6f} | Val Loss (MSE): {epoch_val_loss:.6f}")

        # Save Best Model Checkpoint
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            os.makedirs("models", exist_ok=True)
            torch.save(model.state_dict(), "models/acenet_best.pth")
            print(f"  --> Saved new best checkpoint to 'models/acenet_best.pth'")

    print("\n[INFO] Training Complete!")


if __name__ == "__main__":
    train()