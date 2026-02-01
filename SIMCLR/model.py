from torchvision.transforms import (
    Compose,
    RandomResizedCrop,
    RandomHorizontalFlip,
    GaussianBlur,
    ToTensor,
    RandomApply
)

def get_complete_transform(output_shape, kernel_size, s=1.0):
    """
    Generates a transformation pipeline for image augmentation.
    This pipeline includes random resized cropping, horizontal flipping,
    and optional Gaussian blurring. Color adjustments have been removed to
    focus solely on spatial transformations.

    Args:
        output_shape (tuple): The desired output shape of the transformed images.
        kernel_size (int): The size of the Gaussian blur kernel.
        s (float): A scaling factor that was originally intended for color jitter 
                   but is kept for potential future use in other transformations.

    Returns:
        A torchvision Compose object containing the sequence of transformations.
    """
    rnd_crop = RandomResizedCrop(output_shape)
    rnd_flip = RandomHorizontalFlip(p=0.5)
    gaussian_blur = GaussianBlur(kernel_size=kernel_size)
    rnd_gaussian_blur = RandomApply([gaussian_blur], p=0.5)
    to_tensor = ToTensor()
    image_transform = Compose([
        to_tensor,
        rnd_crop,
        rnd_flip,
        rnd_gaussian_blur,
    ])
    
    return image_transform


class ContrastiveLearningViewGenerator(object):
    """Take two random crops of one image as the query and key."""
    
    def __init__(self, base_transform, n_views=2):
        """
        Initializes the view generator with a specified base transformation
        and number of views.

        Args:
            base_transform: The base transformation applied to each view.
            n_views (int): Number of views or augmented versions of an image to generate.
        """
        self.base_transform = base_transform
        self.n_views = n_views

    def __call__(self, x):
        """
        Applies the base transformation multiple times to create multiple views of the input image.

        Args:
            x: The input image to be transformed.

        Returns:
            A list of transformed images (views).
        """
        views = [self.base_transform(x) for _ in range(self.n_views)]
        return views


class Identity(nn.Module):
    def __init__(self):
        super(Identity, self).__init__()
    def forward(self, x):
        return x

class SimCLR(nn.Module):
    def __init__(self, linear_eval=False):
        super(SimCLR, self).__init__()
        self.linear_eval = linear_eval
        resnet50 = models.resnet50(pretrained=False)
        resnet50.fc = Identity() 
        self.encoder = resnet50
        self.projection = nn.Sequential(
            nn.Linear(2048, 256),  
            nn.ReLU(),
            nn.Linear(256, 256)
        )

    def forward(self, x):
        if not self.linear_eval:
            x = torch.cat(x, dim=0)
        
        encoding = self.encoder(x)
        projection = self.projection(encoding) 
        return projection
    
def cont_loss(features, temp):
    """
    The NTxent Loss.
    
    Args:
        z1: The projection of the first branch
        z2: The projeciton of the second branch
    
    Returns:
        the NTxent loss
    """
    similarity_matrix = torch.matmul(features, features.T) 

    mask = torch.eye(LABELS.shape[0], dtype=torch.bool).to(DEVICE)

    labels = LABELS[~mask].view(LABELS.shape[0], -1) 

    similarity_matrix = similarity_matrix[~mask].view(similarity_matrix.shape[0], -1) 

    positives = similarity_matrix[labels.bool()].view(labels.shape[0], -1) 

    negatives = similarity_matrix[~labels.bool()].view(similarity_matrix.shape[0], -1) 

    logits = torch.cat([positives, negatives], dim=1) 

    labels = torch.zeros(logits.shape[0], dtype=torch.long).to(DEVICE)

    logits = logits / temp
    
    return logits, labels