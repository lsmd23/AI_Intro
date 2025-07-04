import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision

from unified_model.models.base_model import BaseModel


class CVAE(BaseModel):
    """Conditional Variational Autoencoder implementation"""

    def __init__(self, img_size, label_size, latent_size, hidden_size, device="cpu"):
        """
        Args:
            img_size: Size of input image (C, H, W)
            label_size: Size of label (number of classes)
            latent_size: Size of latent space (z)
            hidden_size: Size of hidden layers (for linear layers, mlp, etc.)
            device: Device to use
        """
        super().__init__()
        self.img_size = img_size  # (C, H, W)
        self.img_dim = img_size[0] * img_size[1] * img_size[2]  # C*H*W
        self.label_size = label_size
        self.latent_size = latent_size
        self.hidden_size = hidden_size
        self.device = device

        # Encoder
        # img -> fc ->                          -> fc -> mean   ->
        #                concat -> encoder(MLP)                     z
        # label -> fc ->                        -> fc -> logstd ->
        #########################################################
        #                TODO: VAE Encoder Architecture         #
        #########################################################
        # Hints:
        # 1. We need two seperate layers, one for image and one for label, which can be both linear layers.
        # 2. The output of the two layers could be concatenated and then fed into the encoder.
        # 3. The encoder can be a MLP
        # 4. The mean and logstd could be two seperate linear layers taking the output of the encoder as input.
        #########################################################

        self.img_encoder = nn.Sequential(
            nn.Linear(self.img_dim, hidden_size),
            nn.ReLU(),
            # nn.Dropout(0.1),  # Dropout for regularization
        )

        self.label_encoder = nn.Sequential(
            nn.Linear(label_size, hidden_size),
            nn.ReLU(),
            # nn.Dropout(0.1),  # Dropout for regularization
        )

        self.encoder = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            # nn.Dropout(0.2),  # Dropout for regularization
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),  # ReLU activation
            # nn.Dropout(0.2),  # Dropout for regularization
        )

        self.fc_mean = nn.Sequential(
            nn.Linear(hidden_size, latent_size),
            nn.ReLU(),
        )
        self.fc_logstd = nn.Sequential(
            nn.Linear(hidden_size, latent_size),
            nn.ReLU(),
        )

        #########################################################
        #                     End of TODO                       #
        #########################################################

        # Decoder
        # z -> fc ->
        #                concat -> decoder -> reconstruction
        # label -> fc ->
        #########################################################
        #                TODO: VAE Decoder Architecture         #
        #########################################################
        # Hints:
        # 1. We need two seperate layers, one for latent z and one for label, which can be both linear layers.
        # 2. The output of the two layers could be concatenated and then fed into the decoder.
        # 3. The decoder can be a MLP
        # 4. The decoder should have an output size of the image size.
        #########################################################

        self.z_decoder = nn.Sequential(
            nn.Linear(latent_size, hidden_size),
            nn.ReLU(),
            # nn.Dropout(0.1),  # Dropout for regularization
        )
        self.label_decoder = nn.Sequential(
            nn.Linear(label_size, hidden_size),
            nn.ReLU(),
            # nn.Dropout(0.1),  # Dropout for regularization
        )

        self.decoder = nn.Sequential(
            nn.Linear(hidden_size * 2, hidden_size),
            nn.ReLU(),
            # nn.Dropout(0.2),  # Dropout for regularization
            nn.Linear(
                hidden_size, self.img_dim
            ),  # Output size should match flattened image size
            nn.Sigmoid(),  # Use Sigmoid for pixel values in [0, 1]
        )

        #########################################################
        #                     End of TODO                       #
        #########################################################
        # Move model to specified device
        self.to(device)

    def encode_param(self, x, y):
        """Compute mu and logstd of p(z|x, y)

        Args:
            x: Input image tensor [B, C*H*W]
            y: Input label tensor [B, label_size]

        Returns:
            mu: Mean of latent distribution
            logstd: Log standard deviation of latent distribution
        """
        # Ensure inputs are on the correct device

        x = x.to(self.device)
        y = y.to(self.device)
        # print(f"Encoding x shape: {x.shape}, y shape: {y.shape}")

        x_enc = self.img_encoder(x)
        y_enc = self.label_encoder(y)
        # print(f"x_enc shape: {x_enc.shape}, y_enc shape: {y_enc.shape}")

        h = torch.cat([x_enc, y_enc], dim=1)
        # print(f"Concatenated shape: {h.shape}")
        h = self.encoder(h)
        # print(f"Encoded shape: {h.shape}")

        mu = self.fc_mean(h)
        logstd = self.fc_logstd(h)

        return mu, logstd

    def reparameterize(self, mu, logstd):
        """Reparameterization trick

        Args:
            mu: Mean of latent distribution
            logstd: Log standard deviation of latent distribution

        Returns:
            Sampled latent vector
        """

        #########################################################
        #                     TODO: Reparameterization         #
        #########################################################

        # Sample from standard normal distribution
        std = torch.exp(logstd)
        eps = torch.randn_like(std)
        z = mu + eps * std  # Reparameterization trick

        #########################################################
        #                     End of TODO                       #
        #########################################################
        return z

    def encode(self, x, y):
        """Sample latent z from p(z|x, y)

        Args:
            x: Input image tensor [B, C*H*W]
            y: Input label tensor [B, label_size]

        Returns:
            z: Sampled latent vector
            mu: Mean of latent distribution
            logstd: Log standard deviation of latent distribution
        """
        # Ensure inputs are on the correct device
        # print(f"Encoding x shape: {x.shape}, y shape: {y.shape}")
        x = x.to(self.device)
        y = y.to(self.device)

        mu, logstd = self.encode_param(x, y)
        # print(f"mu shape: {mu.shape}, logstd shape: {logstd.shape}")

        z = self.reparameterize(mu, logstd)
        return z, mu, logstd

    def decode(self, z, y):
        """Decode latent vector and label to reconstruction

        Args:
            z: Latent vector
            y: Label tensor

        Returns:
            Reconstructed image
        """
        # Ensure inputs are on the correct device
        z = z.to(self.device)
        y = y.to(self.device)

        # print(f"z shape: {z.shape}, y shape: {y.shape}")

        z_dec = self.z_decoder(z)
        y_dec = self.label_decoder(y)

        # print(f"z shape: {z.shape}, y shape: {y.shape}")

        h = torch.cat([z_dec, y_dec], dim=1)

        # print(f"Concatenated shape: {h.shape}")
        reconstruction = self.decoder(h)
        # print(f"Reconstruction shape: {reconstruction.shape}")

        return reconstruction

    def forward(self, x, y):
        """Forward pass through the VAE

        Args:
            x: Input image tensor [B, C*H*W]
            y: Input label tensor [B, label_size]

        Returns:
            reconstruction: Reconstructed image
            mu: Mean of latent distribution
            logstd: Log standard deviation of latent distribution
        """
        # Ensure inputs are on the correct device
        x = x.to(self.device)
        y = y.to(self.device)

        z, mu, logstd = self.encode(x, y)
        reconstruction = self.decode(z, y)
        return reconstruction, mu, logstd

    def train_step(self, batch, optimizer):
        """Perform a single training step

        Args:
            batch: Batch data from dataloader (x, y)
            optimizer: Optimizer for the model

        Returns:
            loss: Loss value for this batch
        """
        x, y = batch
        #########################################################
        #                  TODO: VAE Training Step              #
        #########################################################
        # Hints:
        # You can utilize the following pipeline:
        # 1. Flatten the image
        # 2. Convert label to one-hot
        # 3. Forward pass
        # 4. Calculate loss
        # 5. Backward pass & Optimizer step
        #########################################################

        # flatten the image
        x = x.view(x.size(0), -1).to(self.device)

        # Convert label to one-hot
        # print("y shape:", y.shape)
        y_onehot = torch.zeros(x.size(0), self.label_size, device=self.device)
        # print("y_onehot shape:", y_onehot.shape)
        y_onehot.scatter_(1, y.unsqueeze(1).to(self.device), 1)
        # print("y_onehot after scatter:", y_onehot)

        # Forward pass
        reconstruction, mu, logstd = self(x, y_onehot)

        # Calculate loss
        # recon_loss = nn.MSELoss(reduction="sum")(
        #     reconstruction, x
        # )  # Mean Squared Error for reconstruction
        recon_loss = F.binary_cross_entropy(reconstruction, x, reduction="sum")
        kl_loss = -0.5 * torch.sum(1 + logstd - mu.pow(2) - logstd.exp())
        beta = 1.0  # You can adjust this hyperparameter
        loss = recon_loss + beta * kl_loss

        # Backward pass & Optimizer step
        optimizer.zero_grad()
        loss.backward()
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
        optimizer.step()

        # Return average loss for the batch
        return loss.item() / x.size(0)

        #########################################################
        #                     End of TODO                       #
        #########################################################

    def inference(self, n_samples=64, labels=None):
        """Generate samples from random noise

        Args:
            n_samples: Number of samples to generate
            labels: Optional tensor of labels [n_samples, label_size]
                   If None, generates samples for all classes

        Returns:
            Generated samples
        """
        self.eval()

        # If no labels provided, generate samples for all classes
        if labels is None:
            # Create labels for each class
            n_per_class = n_samples // self.label_size
            labels = []
            for i in range(self.label_size):
                label = torch.zeros(n_per_class, self.label_size, device=self.device)
                label[:, i] = 1
                labels.append(label)
            labels = torch.cat(labels, dim=0)
        else:
            # Ensure labels are on the correct device
            labels = labels.to(self.device)

        with torch.no_grad():
            z = torch.randn(labels.shape[0], self.latent_size, device=self.device)
            samples = self.decode(z, labels)
            samples = samples.view(-1, *self.img_size)

        return samples

    def evaluate(self, dataloader):
        """Evaluate reconstruction quality

        Args:
            dataloader: DataLoader for evaluation

        Returns:
            metrics: Dictionary of evaluation metrics
        """
        self.eval()
        total_recon_loss = 0
        total_kl_loss = 0
        total_samples = 0

        with torch.no_grad():
            for x, y in dataloader:
                batch_size = x.size(0)
                x = x.view(batch_size, -1).to(self.device)

                # Convert label to one-hot
                y_onehot = torch.zeros(batch_size, self.label_size, device=self.device)
                y_onehot.scatter_(1, y.unsqueeze(1).to(self.device), 1)

                # Forward pass
                recon_x, mu, logstd = self(x, y_onehot)

                # Calculate losses
                recon_loss = F.binary_cross_entropy(recon_x, x, reduction="sum")
                kl_loss = -0.5 * torch.sum(1 + logstd - mu.pow(2) - logstd.exp())

                total_recon_loss += recon_loss.item()
                total_kl_loss += kl_loss.item()
                total_samples += batch_size

        avg_recon_loss = total_recon_loss / total_samples
        avg_kl_loss = total_kl_loss / total_samples
        avg_total_loss = avg_recon_loss + avg_kl_loss

        return {
            "recon_loss": avg_recon_loss,
            "kl_loss": avg_kl_loss,
            "total_loss": avg_total_loss,
        }

    @torch.no_grad()
    def sample_images(self, label, save=True, save_dir="./vae"):
        """Sample images for given labels

        Args:
            label: Label tensor [B, label_size]
            save: Whether to save images
            save_dir: Directory to save images

        Returns:
            Generated images
        """
        self.eval()
        # Ensure label is on the correct device
        label = label.to(self.device)
        n_samples = label.shape[0]
        samples = self.decode(
            torch.randn(n_samples, self.latent_size, device=self.device), label
        )
        imgs = samples.view(n_samples, *self.img_size).clamp(0.0, 1.0)
        if save:
            os.makedirs(save_dir, exist_ok=True)
            torchvision.utils.save_image(
                imgs, os.path.join(save_dir, "sample.png"), nrow=int(n_samples**0.5)
            )
        return imgs

    @torch.no_grad()
    def make_dataset(
        self, n_samples_per_class=10, save=True, save_dir="./vae/generated/"
    ):
        """Generate dataset with samples for each class

        Args:
            n_samples_per_class: Number of samples per class
            save: Whether to save images
            save_dir: Directory to save images

        Returns:
            None
        """
        self.eval()
        for i in range(self.label_size):
            label = torch.zeros(
                n_samples_per_class, self.label_size, device=self.device
            )
            label[:, i] = 1
            samples = self.decode(
                torch.randn(n_samples_per_class, self.latent_size, device=self.device),
                label,
            )
            imgs = samples.view(n_samples_per_class, *self.img_size).clamp(0.0, 1.0)
            if save:
                os.makedirs(os.path.join(save_dir, str(i)), exist_ok=True)
                for j in range(n_samples_per_class):
                    torchvision.utils.save_image(
                        imgs[j],
                        os.path.join(save_dir, str(i), "{}_{:>03d}.png".format(i, j)),
                    )
